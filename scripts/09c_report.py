"""Assemble the alpha table (objective, price, lower bound, gap, verified V50, bladder V30) from table_*.json, floor_*.json.
usage: 09c_report.py [--tag B] [--out DIR]   (writes alpha_table_<tag>.json and alpha_table_<tag>.md)
Re-verifies every listed plan file on the full grid (src/verify.py) before it enters the table."""
import argparse, glob, json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import config, problem, easy_lp, verify
warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="B"); ap.add_argument("--out", default=str(config.RESULTS_DIR / "improve" / "dvc3"))
ap.add_argument("--unconstrained", type=float, default=None)
a = ap.parse_args(); OUT = Path(a.out)
plans = sorted(OUT.glob(f"plan_{a.tag}*_a*.npz")) + sorted(OUT.glob("plan_B2_a*.npz")) if a.tag == "B" else sorted(OUT.glob(f"plan_{a.tag}*_a*.npz"))
z0 = np.load(plans[0]); angles = [int(v) for v in z0["angles"]]
P = problem.build("prostate", angles); sets = P.sets("disjoint"); spec = easy_lp.Spec(); R = sets["Rectum"]; Bl = sets["Bladder"]
rows = {}
for p in plans:
    z = np.load(p); alpha = float(z["alpha"]); x = z["x"]
    v = verify.verify(P, sets, spec, x, dvcs=[("Rectum", 50.0, alpha)])
    d = P.dose(x); n = int((d[R] > 50 * (1 + 1e-6)).sum())
    rows[p.name] = dict(file=p.name, alpha=alpha, objective=v["objective_recomputed"], n_over=n, V50=n / len(R),
                        bladder_V30=float((d[Bl] > 30).mean()), verified_ok=bool(v["all_ok"]))
unc = a.unconstrained if a.unconstrained else None
tab = json.load(open(OUT / f"table_{a.tag}.json"))
if unc is None:
    unc = min(r["objective"] / (1 + r["price_pct"] / 100) for r in tab if r.get("verified_ok") and "price_pct" in r)
fl = OUT / f"floor_{a.tag}.json"; floor = json.load(open(fl)) if fl.exists() else None
out = []
best = {}
for r in rows.values():
    k = round(r['alpha'], 6)
    if k not in best or r['objective'] < best[k]['objective']: best[k] = r
for r in sorted(best.values(), key=lambda r: -r["alpha"]):
    r["price_pct"] = 100 * (r["objective"] / unc - 1)
    r["lower_bound"] = unc if (floor is None or r["alpha"] >= floor["V50_floor"]) else None   # see REPORT: valid, = unconstrained LP
    r["gap_abs"] = None if r["lower_bound"] is None else r["objective"] - r["lower_bound"]
    r["gap_pct_of_lb"] = None if r["lower_bound"] is None else 100 * r["gap_abs"] / r["lower_bound"]
    out.append(r)
json.dump(dict(unconstrained=unc, floor=floor, rows=out), open(OUT / f"alpha_table_{a.tag}.json", "w"), indent=1)
md = ["| alpha | objective | price % | lower bound | gap | verified V50 (voxels) | bladder V30 | verified |", "|---|---|---|---|---|---|---|---|"]
for r in out:
    md.append(f"| {r['alpha']:.2%} | {r['objective']:.4f} | {r['price_pct']:+.2f} | {r['lower_bound']:.4f} | {r['gap_abs']:.4f} ({r['gap_pct_of_lb']:.2f}%) | "
              f"{r['V50']:.2%} ({r['n_over']}) | {r['bladder_V30']:.1%} | {r['verified_ok']} |")
(OUT / f"alpha_table_{a.tag}.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
