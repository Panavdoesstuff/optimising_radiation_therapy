"""Worker-side evaluation with cutoff for the global fine-angle search (does not change existing functions).
Same exact LP as fine_search.evaluate (all-row generation), but stops early when a relaxation exceeds
`cutoff` (valid prune; the returned 'lb' is only a lower bound, never an objective)."""
import time, warnings
import numpy as np

_W = {}


def init_worker(pool_rows):
    from . import fine_search
    fine_search.init_worker(pool_rows)
    _W["fs"] = fine_search


def evaluate_cutoff(args):
    angles, cutoff = args
    from . import hard_bao, bao_search
    fw = _W["fs"]._W
    angles = sorted(int(a) for a in angles)
    t0 = time.time()
    red = hard_bao.build_reduced(angles, fw["sets"], use_cache=False)
    hard_bao.add_rows(red, fw["pool"])
    n0 = len(red.body)
    r = bao_search.rowgen_cutoff(red, fw["spec"], fw["sets"], list(range(len(angles))), cutoff)
    out = dict(angles=angles, cutoff=cutoff)
    if r.get("pruned"):
        out.update(pruned=True, lb=r["lb"])
    elif r["success"] and r["converged"]:
        out.update(objective=float(r["objective"]))
    else:
        out.update(failed=True, message=r.get("message"))
    out["time"] = time.time() - t0
    new = red.rows[red.body[n0:]]
    if len(new):
        fw["pool"] = np.union1d(fw["pool"], new)
    return out
