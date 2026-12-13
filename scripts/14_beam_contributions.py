"""Mean dose each beam of the main plans gives to the rectum, bladder, body and PTV 68 (Gy), and the bladder dose it costs
per Gy of tumour dose. Source of the bladder explanation in the report (Section 4.1). Nothing is optimised; prints a table.
    usage: scripts/14_beam_contributions.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from src import config, problem
P0=problem.build("prostate",config.PROSTATE_5); S=P0.sets("disjoint")
for f in ["results/easy_solution.npz","results/enum/best_K5.npz","results/improve/cert18b/best_K5.npz","results/improve/global/best_K5.npz","results/improve/global/best_K6.npz"]:
    z=np.load(ROOT / f); ang=sorted(int(a) for a in z["angles"]); off=0; print(f)
    for a in ang:
        P=problem.build("prostate",[a]); n=P.D.shape[1]
        x=z["x"][off:off+n]; off+=n; d=P.dose(x)
        print(f"  {a:4d} rect {d[S['Rectum']].mean():5.2f} blad {d[S['Bladder']].mean():5.2f} body {d[S['BODY']].mean():5.2f} ptv68 {d[S['PTV_68']].mean():5.1f}  blad/ptv {d[S['Bladder']].mean()/d[S['PTV_68']].mean():.2f}")
    assert off==len(z["x"])
