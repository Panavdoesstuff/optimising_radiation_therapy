"""The synthetic phantom (no data needed): its objects plug into the real solvers and agree."""
import itertools
import numpy as np
import pytest
from src import easy_lp, hard_bao, hard_dvc, phantom, verify


@pytest.fixture(scope="module")
def ph():
    return phantom.build(angles=list(range(0, 360, 36)) + [84, 102])


def test_structures(ph):
    s = ph.sets_disjoint
    assert all(len(s[k]) > 0 for k in ("PTV_68", "PTV_56", "Rectum", "Bladder", "BODY"))
    tgt = np.union1d(s["PTV_68"], s["PTV_56"])
    for k in ("Rectum", "Bladder", "BODY"):
        assert len(np.intersect1d(s[k], tgt)) == 0           # disjoint from the targets
    assert np.all(np.isin(tgt, ph.sets_raw["BODY"]))           # targets inside the body
    D = ph.beams[0]
    outside = np.setdiff1d(np.arange(D.shape[0]), ph.sets_raw["BODY"])
    assert D[outside].nnz == 0                                  # no dose outside the body


def test_beam_geometry(ph):
    """A beam from 0° (anterior) enters at the front: anterior voxels on its axis get more dose
    than posterior ones at the same lateral position."""
    d = ph.beams[0] @ np.ones(ph.beams[0].shape[1])
    xy = ph.coords
    axis = np.abs(xy[:, 0]) < 3
    front = d[axis & (xy[:, 1] > 50) & (xy[:, 1] < 70)].mean()
    back = d[axis & (xy[:, 1] < -50) & (xy[:, 1] > -70)].mean()
    assert front > back > 0


def test_problem_and_reduced_agree(ph):
    """The easy LP (problem.Problem) and the reduced exact LP (hard_bao.Reduced) are the same model."""
    beams = [0, 72, 144, 216, 288]
    spec = easy_lp.Spec()
    P = ph.problem(beams)
    r1 = easy_lp.solve_lp_rowgen(P, spec, P.sets("disjoint"), verbose=False)
    red = ph.reduced(beams)
    r2 = hard_bao.rowgen_restricted(red, spec, ph.sets_disjoint, list(range(5)), verbose=False)
    assert r1["success"] and r1["converged"] and r2["success"] and r2["converged"]
    assert r1["objective"] == pytest.approx(r2["objective"], rel=1e-6)
    assert verify.verify(P, ph.sets_disjoint, spec, r2["x"], solver_objective=r2["objective"])["all_ok"]


def test_milp_matches_enumeration(ph):
    grid = list(range(0, 360, 36))
    spec = easy_lp.Spec()
    red = ph.reduced(grid)
    best = min((hard_bao.rowgen_restricted(red, spec, ph.sets_disjoint, list(c), verbose=False)
                for c in itertools.combinations(range(len(grid)), 3)),
               key=lambda r: r["objective"] if r["success"] else np.inf)
    m = hard_bao.solve_bao(red, spec, 3, time_limit=60)      # rows from enumeration are in `red`
    assert m["success"]
    assert m["objective"] == pytest.approx(best["objective"], rel=1e-4)


def test_dvc_plan_is_feasible(ph):
    beams = [0, 72, 144, 216, 288]
    spec = easy_lp.Spec()
    P = ph.problem(beams)
    sets = ph.sets_disjoint
    r = easy_lp.solve_lp_rowgen(P, spec, sets, verbose=False)
    x0 = r["x"][:P.n_beamlets]
    R = sets["Rectum"]
    n0 = int((P.dose(x0)[R] > 30.0).sum())
    a = (n0 - 1 + 0.5) / len(R)
    out = hard_dvc.fix_and_resolve(P, spec, sets, [hard_dvc.DVC("Rectum", 30.0, a)], x0, verbose=False)
    b = out["best"]
    assert b is not None and b["objective"] >= r["objective"] - 1e-9     # a limit can only cost
    assert verify.verify(P, sets, spec, b["x"], dvcs=[("Rectum", 30.0, a)])["all_ok"]
