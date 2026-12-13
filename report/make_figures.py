#!/usr/bin/env python3
"""Regenerate report figures (no solver, no dose matrices).
 - copies the dose figures produced by scripts/08_final_figures.py (fig8, fig9, fig11) into report/figs
   (rerun scripts/08_final_figures.py yourself if the best plans changed; it needs the dose matrices)
 - draws fig_budget.pdf (objective vs beam budget) and fig_tradeoff.pdf (rectum vs bladder trade-off) from numbers.json
Run after make_numbers.py:  python3 report/make_figures.py
"""
import json, shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = HERE.parent / "results"
F = HERE / "figs"; F.mkdir(exist_ok=True)
for src, dst in [("fig11_dose_maps_final.png", "dose_maps.png"), ("fig8_dvh_final.png", "dvh.png"),
                 ("fig9_dvc_tradeoff_final.png", "dvc_tradeoff.png")]:
    if (R / src).exists():
        shutil.copy(R / src, F / dst)
J = json.loads((HERE / "numbers.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
Ks = [3, 4, 5, 6]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
eq = {int(k): v["best"] for k, v in J.get("equi", {}).items()}
ax.plot(list(eq), list(eq.values()), "x", color="#52514e", ms=7, mew=1.8, label="Equispaced beams, best rotation solved")
ax.plot(5, J["easy"], "o", mfc="none", mec="#52514e", ms=7, mew=1.6, label="Easy plan (5 equispaced from 0$^\\circ$)")
ax.plot(Ks, [J["K"][str(k)]["cert36"] for k in Ks], "^-", color="#2a78d6", label="Proven optimum, 36$^\\circ$ grid")
c18 = [(k, J["K"][str(k)]["cert18"]) for k in Ks if J["K"][str(k)]["cert18"]]
ax.plot([k for k, _ in c18], [v for _, v in c18], "D-", ms=6, color="#1a4a8c", label="Proven optimum, 18$^\\circ$ grid")
K2 = [int(k) for k in sorted(J["K"])]
ax.plot(K2, [J["K"][str(k)]["best"] for k in K2], "o-", color="#eb6834", label="Best found, any 2$^\\circ$ angle")
for k in K2:
    ax.annotate(f'{J["K"][str(k)]["best"]:.1f}', (k, J["K"][str(k)]["best"]), textcoords="offset points", xytext=(-4, -13), fontsize=8, color="#b4481c", ha="right" if k > 3 else "center")
if J.get("global_lb"):
    ax.axhline(J["global_lb"], ls="--", color="#444", lw=1)
    ax.text(3.0, J["global_lb"] + .6, f'proven lower bound for any number of beams: {int(J["global_lb"] * 10) / 10:.1f}', fontsize=8, color="#444")
ax.set_ylim(27, 66); ax.set_xticks(K2); ax.set_xlabel("number of beams K"); ax.set_ylabel("objective (lower is better)")
ax.legend(frameon=False, fontsize=7.5, loc="upper right"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(F / "fig_budget.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.2, 3.4))
OFF = {"Easy": (-60, 8), "CertFive": (8, 2), "CertFiveB": (8, 4), "BestFive": (8, -2), "BestSix": (8, -3)}
cols = {"Easy": "#52514e", "CertFive": "#2a78d6", "CertFiveB": "#184f95", "BestFive": "#1baf7a", "BestSix": "#eb6834"}
for t, c in cols.items():
    try:
        x, y = float(J[t]["rect_mean"]), float(J[t]["bladder_V30"])
    except ValueError:
        continue
    ax.scatter(x, y, s=60, color=c, zorder=3)
    ax.annotate(J[t]["label"].replace("$^\\circ$", "°"), (x, y), textcoords="offset points", xytext=OFF.get(t, (6, 4)), fontsize=7.5)
ax.set_xlim(18, 36); ax.set_ylim(24, 56)
ax.axhline(30, color="#b00", lw=1, ls="--"); ax.text(ax.get_xlim()[1] - .2, 31.0, "project brief: bladder V30 $\\leq$ 30%", ha="right", color="#b00", fontsize=8)
ax.set_xlabel("rectum mean dose (Gy)"); ax.set_ylabel("bladder V30 (% above 30 Gy)"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(F / "fig_tradeoff.pdf"); plt.close(fig)
print("figures written to", F)
