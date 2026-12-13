"""Rectal V50 limit, third round: LP machinery for ranking-based heuristics and valid lower bounds.

One persistent highspy LP with variables [x (beamlets), e (one excess per rectal voxel)]:
    base rows (coverage, caps, generated body rows),   D_R x - e <= T,   e >= 0,
    one aggregated "budget" row   sum_i omega_i e_i <= rhs   (inactive until set),
and a per-solve objective  mu * c'x + w'e.  Per-voxel mode through the bounds of e_i:
hard (ub 0), free (ub = e_max), hinge (cost w_i).  Body cap by row generation (rows never removed).

Everything that is a plan is feasible (upper bound); `certified_bound` recomputes a Lagrangian bound from the
duals and the rows, independent of the solver's reported objective.
"""
import numpy as np
import scipy.sparse as sp
from . import config, easy_lp

T = 50.0


class Dvc:
    def __init__(self, P, spec, sets, rows, e_max=None):
        import highspy
        self.hs = highspy
        self.P, self.spec, self.sets = P, spec, sets
        self.R, self.N = sets["Rectum"], sets["BODY"]
        nR = self.nR = len(self.R)
        m = easy_lp.build_model(P, spec, sets, extra_cap=np.asarray(rows, np.int64))
        self.nx = m.n_x
        self.cx = m.c.copy()
        self.e_max = np.full(nR, spec.d_cap - T) if e_max is None else np.asarray(e_max, float)   # valid: d_i <= d_cap
        h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
        inf = highspy.kHighsInf
        h.addVars(self.nx + nR, np.concatenate([m.lb, np.zeros(nR)]), np.concatenate([m.ub, np.full(nR, inf)]))
        Ah = sp.hstack([self.P.D[self.R], -sp.identity(nR, format="csr")], format="csr")
        A = sp.vstack([sp.hstack([m.A_ub, sp.csr_matrix((m.A_ub.shape[0], nR))], format="csr"), Ah], format="csr")
        b = np.concatenate([m.b_ub, T * np.ones(nR)])
        self.add_rows_csr(h, A, np.full(A.shape[0], -inf), b)
        self.bud_row = A.shape[0]
        h.addRow(-inf, inf, 0, np.zeros(0, np.int32), np.zeros(0))
        self.h = h
        self.in_rows = set(np.asarray(rows, np.int64).tolist()) | set(m.idx["cap"].tolist())
        self.idx_all = np.arange(self.nx + nR, dtype=np.int32)
        self.idx_e = np.arange(self.nx, self.nx + nR, dtype=np.int32)
        self.omega = np.zeros(nR)

    @staticmethod
    def add_rows_csr(h, A, lo, hi):
        h.addRows(A.shape[0], lo, hi, A.nnz, A.indptr[:-1].astype(np.int32), A.indices.astype(np.int32), A.data)

    def set_budget(self, omega, rhs):
        """sum_i omega_i e_i <= rhs  (omega None / rhs None switches the row off)."""
        h = self.h; inf = self.hs.kHighsInf
        omega = np.zeros(self.nR) if omega is None else np.asarray(omega, float)
        for i in np.flatnonzero(omega != self.omega):
            h.changeCoeff(self.bud_row, self.nx + int(i), float(omega[i]))
        self.omega = omega.copy()
        h.changeRowBounds(self.bud_row, -inf, inf if rhs is None else float(rhs))

    def solve(self, hard=None, free=None, w=None, mu=1.0, max_iter=40):
        """hard/free: bool masks over rectal voxels. Others: e_i in [0, e_max] with cost w_i (default 0 -> use budget).
        Returns dict(success, x, e, d, cost (= c'x), rc_e, duals) or success=False."""
        hs, h, nR, nx = self.hs, self.h, self.nR, self.nx
        hard = np.zeros(nR, bool) if hard is None else hard
        free = np.zeros(nR, bool) if free is None else free
        wv = np.zeros(nR) if w is None else np.asarray(w, float)
        cost = np.where(hard | free, 0.0, wv)
        eub = np.where(hard, 0.0, self.e_max)
        h.changeColsCost(nx + nR, self.idx_all, np.concatenate([mu * self.cx, cost]))
        h.changeColsBounds(nR, self.idx_e, np.zeros(nR), eub)
        for it in range(max_iter):
            h.run()
            st = h.getModelStatus()
            if st != hs.HighsModelStatus.kOptimal:
                return dict(success=False, message=str(st))
            sol = h.getSolution()
            v = np.array(sol.col_value)
            x = v[:nx]
            d = self.P.dose(x)
            N = self.N
            over = N[d[N] > self.spec.d_cap * (1 + config.BODY_ROWGEN_TOL)]
            if len(over) == 0:
                return dict(success=True, x=x, e=v[nx:], d=d, cost=float(self.cx @ x), obj=float(h.getInfo().objective_function_value),
                            rc_e=np.array(sol.col_dual)[nx:], row_dual=np.array(sol.row_dual))
            new = np.setdiff1d(N[d[N] > self.spec.d_cap - config.BODY_ROWGEN_MARGIN], np.fromiter(self.in_rows, np.int64))
            A = sp.hstack([self.P.D[new], sp.csr_matrix((len(new), nR))], format="csr")
            self.add_rows_csr(h, A, np.full(len(new), -hs.kHighsInf), self.spec.d_cap * np.ones(len(new)))
            self.in_rows |= set(new.tolist())
        return dict(success=False, message="rowgen not converged")

    def solve_xcost(self, cvec, rowgen=False, max_iter=40):
        """Solve min cvec'x over the plan constraints (e free, no budget): used for per-voxel floors/ceilings.
        Without rowgen the body cap is only on the rows already in the model (a relaxation: bounds stay valid).
        Returns (objective, x, converged)."""
        hs, h, nx, nR = self.hs, self.h, self.nx, self.nR
        self.set_budget(None, None)
        h.changeColsCost(nx + nR, self.idx_all, np.concatenate([cvec, np.zeros(nR)]))
        h.changeColsBounds(nR, self.idx_e, np.zeros(nR), np.full(nR, hs.kHighsInf))
        for it in range(max_iter if rowgen else 1):
            h.run()
            if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
                return np.nan, None, False
            x = np.array(h.getSolution().col_value)[:nx]
            obj = float(h.getInfo().objective_function_value)
            if not rowgen:
                return obj, x, True
            d = self.P.dose(x); N = self.N
            if not (d[N] > self.spec.d_cap * (1 + config.BODY_ROWGEN_TOL)).any():
                return obj, x, True
            new = np.setdiff1d(N[d[N] > self.spec.d_cap - config.BODY_ROWGEN_MARGIN], np.fromiter(self.in_rows, np.int64))
            A = sp.hstack([self.P.D[new], sp.csr_matrix((len(new), nR))], format="csr")
            self.add_rows_csr(h, A, np.full(len(new), -hs.kHighsInf), self.spec.d_cap * np.ones(len(new)))
            self.in_rows |= set(new.tolist())
        return obj, x, False

    def certified_bound(self, mu=1.0):
        """Valid lower bound on the LP just solved (any lam >= 0), recomputed from the model matrix:
        LB = -lam'b + sum_j min(0, rc_j) ub_j  with rc = c + A'lam.  e_i has ub = its current ub; x has ub x_max.
        The model rows are real constraints of the relaxation, so this bounds every feasible plan of that relaxation."""
        h = self.h; lp = h.getLp()
        A = sp.csc_matrix((lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_),
                          shape=(lp.num_row_, lp.num_col_)).tocsr()
        sol = h.getSolution()
        lam = np.maximum(0.0, -np.array(sol.row_dual))
        b = np.array(lp.row_upper_)
        c = np.array(lp.col_cost_)
        ub = np.array(lp.col_upper_)
        fin = np.isfinite(b)
        rc = c + A.T @ lam
        neg = np.minimum(0.0, rc) * np.where(np.isfinite(ub), ub, np.where(rc < 0, np.inf, 0.0))
        return float(-(lam[fin] * b[fin]).sum() + np.nan_to_num(neg, neginf=-1e30).sum())


def count_hot(d, R, thr=T * (1 + 1e-6)):
    return int((d[R] > thr).sum())


class Lean:
    """Lean relaxation (no body-cap rows, no plan-cost row): x >= 0, x <= x_max, coverage rows on the targets,
    d <= d_cap on T68, T56, rectum, bladder, and e_i >= d_i - T on rectal voxels. Every plan satisfies these rows, so
    any LP value over them is a valid bound for every feasible plan on this beam set. Used for per-voxel floors
    and the minimum of sum_i e_i (hence a floor on the number of voxels above T)."""

    def __init__(self, P, spec, sets):
        import highspy
        self.hs = highspy; self.P = P; self.spec = spec
        T68, T56, R, B = (sets[k] for k in ("PTV_68", "PTV_56", "Rectum", "Bladder"))
        self.R = R; nR = self.nR = len(R); nx = self.nx = P.n_beamlets
        cap = np.unique(np.concatenate([T68, T56, R, B]))
        D = P.D
        h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
        inf = highspy.kHighsInf
        h.addVars(nx + nR, np.zeros(nx + nR), np.concatenate([np.full(nx, spec.x_max), np.full(nR, inf)]))
        z = lambda n: sp.csr_matrix((n, nR))
        blocks = [sp.hstack([-D[T68], z(len(T68))]), sp.hstack([-D[T56], z(len(T56))]),
                  sp.hstack([D[cap], z(len(cap))]), sp.hstack([D[R], -sp.identity(nR)])]
        rhs = [np.full(len(T68), -spec.rx68), np.full(len(T56), -spec.rx56), np.full(len(cap), spec.d_cap), np.full(nR, T)]
        A = sp.vstack(blocks, format="csr")
        Dvc.add_rows_csr(h, A, np.full(A.shape[0], -inf), np.concatenate(rhs))
        self.h = h; self.D_R = D[R]; self.idx = np.arange(nx + nR, dtype=np.int32)

    def solve(self, cx, ce):
        h = self.h
        h.changeColsCost(self.nx + self.nR, self.idx, np.concatenate([cx, ce]))
        h.run()
        if h.getModelStatus() != self.hs.HighsModelStatus.kOptimal:
            return None
        v = np.array(h.getSolution().col_value)
        return dict(obj=float(h.getInfo().objective_function_value), x=v[:self.nx], e=v[self.nx:])

    def certified(self, cx, ce):
        """Lagrangian recomputation of the last LP: valid lower bound on min cx'x + ce'e over the lean rows."""
        h = self.h; lp = h.getLp()
        A = sp.csc_matrix((lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_),
                          shape=(lp.num_row_, lp.num_col_)).tocsr()
        lam = np.maximum(0.0, -np.array(h.getSolution().row_dual))
        b = np.array(lp.row_upper_); c = np.concatenate([cx, ce]); ub = np.array(lp.col_upper_)
        rc = c + A.T @ lam
        neg = np.where(rc < 0, rc * np.where(np.isfinite(ub), ub, 1e30), 0.0)
        return float(-(lam * b).sum() + neg.sum())
