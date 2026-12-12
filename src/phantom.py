"""A small synthetic prostate-like patient, so the whole method runs without the CORT data.

One axial slice (96 x 96 voxels of 3 mm) with an elliptical body, a high-dose target (PTV_68), a
low-dose target ring around it (PTV_56), the rectum behind it and the bladder in front, both
slightly overlapping the PTV_56 margin as they do in the real case. Beams can come from every 2°.

Dose model (a simple pencil-beam stand-in for the CORT matrices): each beam has 5 mm beamlets
across the target; a beamlet's dose is its lateral profile (a box blurred by a Gaussian penumbra)
times a depth-dose curve (build-up, then exponential attenuation from the body surface). Units are
chosen so that the CORT prescriptions (68 / 56 Gy) and x_max work unchanged.

The phantom produces the same objects as the real loaders (`problem.Problem` and
`hard_bao.Reduced` with a full beam cache), so the solvers, verifier and plots are the same code.
The numbers it gives are not the CORT numbers and are not used anywhere in results/SUMMARY.md.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.special import erf

from . import problem
from .hard_bao import Reduced

NX = NY = 96                 # voxels (right-left, anterior-posterior)
VOXEL_MM = 3.0
BODY_AXES = (130.0, 90.0)    # ellipse semi-axes (lateral, AP), mm
STRUCTS = {                  # name: (centre x, centre y, radius) in mm; y > 0 is anterior
    "PTV_68": (0.0, 0.0, 18.0),
    "PTV_56": (0.0, 0.0, 28.0),
    "Rectum": (4.0, -40.0, 16.0),
    "Bladder": (-4.0, 46.0, 24.0),
}
BEAMLET_MM = 5.0
FIELD_HALF_MM = 40.0         # beamlets cover |s| <= 40 mm, i.e. the PTV_56 plus margin
PENUMBRA_MM = 2.5
BUILDUP_MM = 8.0
MU_PER_MM = 0.0045           # ~6 MV attenuation in water
GY_PER_UNIT = 0.01
SPARSE_TOL = 1e-3            # drop entries below this fraction of a beamlet's maximum
ALL_ANGLES = list(range(0, 360, 2))


@dataclass
class Phantom:
    grid: dict
    sets_raw: dict
    sets_disjoint: dict
    beams: dict          # angle -> full CSR dose matrix (n_voxels x n_beamlets of that beam)
    coords: np.ndarray   # (n_voxels, 2) voxel centres in mm (x, y)

    def problem(self, angles):
        """problem.Problem over these gantry angles (same class the CORT loader returns)."""
        angles = [int(a) for a in angles]
        mats = [self.beams[a] for a in angles]
        boc = np.concatenate([np.full(m.shape[1], b, np.int32) for b, m in enumerate(mats)])
        P = problem.Problem("phantom", angles, sp.hstack(mats, format="csr"), boc, self.grid)
        P._sets["raw"] = self.sets_raw
        P._sets["disjoint"] = self.sets_disjoint
        return P

    def reduced(self, angles):
        """hard_bao.Reduced over these angles, with every beam's full matrix in the cache, so
        rowgen_restricted / full_dose never touch the CORT loader."""
        s = self.sets_disjoint
        T68, T56, R, B, N = (s[k] for k in ("PTV_68", "PTV_56", "Rectum", "Bladder", "BODY"))
        rows = np.unique(np.concatenate([T68, T56, R, B]))
        pos = lambda S: np.searchsorted(rows, S)
        loc = dict(T68=pos(T68), T56=pos(T56), R=pos(R), B=pos(B), cap=np.arange(len(rows)))
        mats = [self.beams[int(a)] for a in angles]
        D = sp.hstack([m[rows] for m in mats], format="csr")
        cost = {k: np.concatenate([np.asarray(m[S].mean(axis=0)).ravel() for m in mats])
                for k, S in (("R", R), ("B", B), ("N", N))}
        boc = np.concatenate([np.full(m.shape[1], b, np.int32) for b, m in enumerate(mats)])
        return Reduced([int(a) for a in angles], D, rows, loc, cost, boc, len(rows),
                       beam_cache={int(a): self.beams[int(a)] for a in angles})


def _depth_to_surface(px, py, sx, sy, a, b):
    """Distance from points (px, py) inside the ellipse back to its surface along (sx, sy)."""
    A = (sx / a) ** 2 + (sy / b) ** 2
    Bq = 2 * (px * sx / a ** 2 + py * sy / b ** 2)
    C = (px / a) ** 2 + (py / b) ** 2 - 1
    return (-Bq + np.sqrt(np.maximum(Bq ** 2 - 4 * A * C, 0))) / (2 * A)


def beam_matrix(angle, coords, inside):
    """Dose matrix of one beam. Gantry angle 0 is anterior; the beam comes from (sin, cos)."""
    th = np.deg2rad(angle)
    src = np.array([np.sin(th), np.cos(th)])          # unit vector towards the source
    perp = np.array([np.cos(th), -np.sin(th)])        # beam's-eye-view lateral axis
    p = coords[inside]
    depth = _depth_to_surface(p[:, 0], p[:, 1], src[0], src[1], *BODY_AXES)
    pdd = (1 - np.exp(-depth / BUILDUP_MM)) * np.exp(-MU_PER_MM * depth)
    s = p @ perp
    edges = np.arange(-FIELD_HALF_MM, FIELD_HALF_MM + 1e-9, BEAMLET_MM)
    k = np.sqrt(2) * PENUMBRA_MM
    prof = 0.5 * (erf((s[:, None] - edges[None, :-1]) / k) - erf((s[:, None] - edges[None, 1:]) / k))
    M = GY_PER_UNIT * prof * pdd[:, None]
    M[M < SPARSE_TOL * M.max(axis=0, keepdims=True)] = 0
    full = np.zeros((coords.shape[0], M.shape[1]))
    full[inside] = M
    return sp.csr_matrix(full)


def build(angles=ALL_ANGLES):
    # voxel index = iy + NY * ix (AP fastest), matching problem.reshape_volume's Fortran order;
    # row iy = 0 is anterior.
    ix, iy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    ix, iy = ix.ravel(), iy.ravel()
    x = (ix - (NX - 1) / 2) * VOXEL_MM
    y = ((NY - 1) / 2 - iy) * VOXEL_MM
    order = np.argsort(iy + NY * ix)
    coords = np.column_stack([x, y])[order]
    inside = (coords[:, 0] / BODY_AXES[0]) ** 2 + (coords[:, 1] / BODY_AXES[1]) ** 2 <= 1
    idx = np.arange(len(coords))

    def disc(cx, cy, r):
        return idx[(coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2 <= r ** 2]

    raw = {n: disc(*c) for n, c in STRUCTS.items()}
    raw["BODY"] = idx[inside]
    dis = dict(raw)
    dis["PTV_56"] = np.setdiff1d(raw["PTV_56"], raw["PTV_68"])
    tgt = np.union1d(raw["PTV_68"], raw["PTV_56"])
    for n in ("Rectum", "Bladder", "BODY"):
        dis[n] = np.setdiff1d(raw[n], tgt)
    grid = dict(shape=(NX, NY, 1), voxel_mm=(VOXEL_MM, VOXEL_MM, VOXEL_MM))
    beams = {int(a): beam_matrix(a, coords, inside) for a in angles}
    return Phantom(grid, raw, dis, beams, coords)
