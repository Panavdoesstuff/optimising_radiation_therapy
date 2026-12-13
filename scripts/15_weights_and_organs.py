"""Two checks on how far the conclusions carry.

organs   Dose-volume figures on the WHOLE rectum and bladder, next to the figures used elsewhere in the project
         (organ voxels outside the targets). Uses only the raw-data functions of scripts/10_independent_check.py.
         -> results/whole_organ_metrics.csv
weights  Solve again with other objective weights: (a) the main beam sets, (b) every 5-beam subset of the 36-degree grid,
         so the best beams under each weighting are proven on that grid.
         -> results/improve/robust/weights.json, results/improve/robust/grid36_<case>.jsonl
    usage: .venv/bin/python scripts/15_weights_and_organs.py organs | weights [workers]
"""
import csv, importlib.util, itertools, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
R = ROOT / "results"; OUT = R / "improve/robust"; OUT.mkdir(exist_ok=True, parents=True)

PLANS = [("Easy", "results/easy_solution.npz", [0, 72, 144, 216, 288]),
         ("CertFive", "results/enum/best_K5.npz", [108, 144, 180, 216, 252]),
         ("CertFiveB", "results/improve/cert18b/best_K5.npz", [90, 126, 180, 198, 234]),
         ("BestFive", "results/improve/global/best_K5.npz", [90, 126, 172, 190, 240]),
         ("BestSix", "results/improve/global/best_K6.npz", [84, 112, 130, 172, 190, 238]),
         ("BestSeven", "results/improve/global/best_K7.npz", [74, 112, 130, 172, 190, 236, 270])]
PLANS += [(f"BestSixLimit{v}", f"results/improve/robust/bladder_goal_K6_{v}0.npz", [84, 112, 130, 172, 190, 238]) for v in (38, 37, 36)]
SETS = {"easy": [0, 72, 144, 216, 288], "rotation": [20, 92, 164, 236, 308], "cert18": [90, 126, 180, 198, 234],
        "best5": [90, 126, 172, 190, 240], "best6": [84, 112, 130, 172, 190, 238]}
CASES = {"base": (1, .6, .6), "rectum2": (2, .6, .6), "bladder2": (1, 1.2, .6), "body2": (1, .6, 1.2), "equal": (1, 1, 1)}


def organs():
    s = importlib.util.spec_from_file_location("chk", ROOT / "scripts/10_independent_check.py")
    chk = importlib.util.module_from_spec(s); s.loader.exec_module(chk)
    rows = []
    for tag, path, ang in PLANS:
        x = np.load(ROOT / path)["x"]; o = 0; d = 0
        for a in ang:
            D = chk.load_beam(a); d = d + D @ x[o:o + D.shape[1]]; o += D.shape[1]
        assert o == len(x)
        S = chk.get_sets(len(d)); row = dict(plan=tag, file=path, angles=" ".join(map(str, ang)))
        for org, t in (("Rectum", 50.0), ("Bladder", 30.0)):
            whole, part = chk.load_voi(org), S[org]
            hot = lambda v: float((d[v] > t * (1 + 1e-6)).mean())
            row.update({f"{org}_voxels_whole": len(whole), f"{org}_voxels_outside": len(part),
                        f"{org}_V{t:.0f}_outside": f"{hot(part):.6f}", f"{org}_V{t:.0f}_whole": f"{hot(whole):.6f}",
                        f"{org}_mean_outside": f"{d[part].mean():.4f}", f"{org}_mean_whole": f"{d[whole].mean():.4f}"})
        rows.append(row); print(row, flush=True)
    with open(R / "whole_organ_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


_E = {}


def init():
    from src import bao_search, config, problem
    _E["sets"] = problem.build("prostate", config.PROSTATE_5).sets("disjoint"); _E["pool"] = bao_search.load_pool()


def solve(job):
    """Exact LP (all-row generation) for one beam set and one weighting."""
    from src import easy_lp, hard_bao
    case, angles = job
    wR, wB, wN = CASES[case]; spec = easy_lp.Spec(w_R=wR, w_B=wB, w_N=wN); t = time.time()
    red = hard_bao.build_reduced(sorted(angles), _E["sets"], use_cache=False); hard_bao.add_rows(red, _E["pool"])
    r = hard_bao.rowgen_active(red, spec, _E["sets"], list(range(len(angles))))
    out = dict(case=case, angles=sorted(angles), converged=bool(r["converged"]), message=r["message"])
    if r["converged"]:
        means = {k: float(red.cost[k] @ r["x"]) for k in "RBN"}
        out.update(objective=float(r["objective"]), means=means)
    out["time"] = time.time() - t
    return out


def weights(nw):
    res = {}
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        for q in ex.map(solve, [(c, s) for c in CASES for s in SETS.values()]):
            name = next(k for k, v in SETS.items() if v == q["angles"]); res.setdefault(q["case"], {})[name] = q
            print(q["case"], name, q.get("objective"), f"{q['time']:.0f}s", flush=True)
        for c in CASES:
            f = OUT / f"grid36_{c}.jsonl"; done = {}
            if f.exists(): done = {tuple(q["angles"]): q for q in map(json.loads, open(f))}
            todo = [(c, list(s)) for s in itertools.combinations(range(0, 360, 36), 5) if s not in done]
            with open(f, "a") as h:
                for q in ex.map(solve, todo):
                    done[tuple(q["angles"])] = q; h.write(json.dumps(q) + "\n"); h.flush()
            assert len(done) == 252
            ok = sorted((q for q in done.values() if q["converged"]), key=lambda q: q["objective"])
            bad = [q for q in done.values() if not q["converged"] and "nfeasible" not in q["message"]]
            res[c]["grid36"] = dict(best=ok[0], second=ok[1], solved=len(ok), unresolved=len(bad),
                                    rank_of_base_best=1 + [q["angles"] for q in ok].index([108, 144, 180, 216, 252]))
            res[c]["weights"] = CASES[c]
            print(c, "36-degree optimum", ok[0]["angles"], ok[0]["objective"], "unresolved", len(bad), flush=True)
            (OUT / "weights.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    organs() if sys.argv[1] == "organs" else weights(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
