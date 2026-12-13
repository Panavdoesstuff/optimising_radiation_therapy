#!/usr/bin/env python3
"""Regenerate report figures (no solver, no dose matrices).
 - fig_budget.pdf (objective vs beam budget), fig_tradeoff.pdf (rectum vs bladder), fig_bladder.pdf (whole-bladder limit),
   fig_dvc.pdf (rectal limit). fig_dose.pdf and fig_dvh.pdf need the dose matrices: scripts/18_report_figures.py
Run after make_numbers.py:  python3 report/make_figures.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = HERE.parent / "results"
F = HERE / "figs"; F.mkdir(exist_ok=True)
J = json.loads((HERE / "numbers.json").read_text())
plt.rcParams.update({"font.size": 9, "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral"], "mathtext.fontset": "stix", "axes.linewidth": .7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
Ks = [3, 4, 5, 6]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
eq = {int(k): v["best"] for k, v in J.get("equi", {}).items()}
ax.plot(list(eq), list(eq.values()), "x", color="#52514e", ms=7, mew=1.8, label="Equispaced beams, best rotation solved")
ax.plot(5, J["easy"], "o", mfc="none", mec="#52514e", ms=7, mew=1.6, label="Easy plan (5 equispaced from 0$^\\circ$)")
ax.plot(Ks, [J["K"][str(k)]["cert36"] for k in Ks], "^-", color="#7fb2ea", label="Proven optimum, 36$^\\circ$ grid")
c18 = [(k, J["K"][str(k)]["cert18"]) for k in Ks if J["K"][str(k)]["cert18"]]
ax.plot([k for k, _ in c18], [v for _, v in c18], "D-", ms=6, color="#1a4a8c", label="Proven optimum, 18$^\\circ$ grid")
K2 = [int(k) for k in sorted(J["K"])]
ax.plot(K2, [J["K"][str(k)]["best"] for k in K2], "o-", color="#e0602a", label="Best found, any 2$^\\circ$ angle")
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
cols = {"Easy": "#52514e", "CertFive": "#7fb2ea", "CertFiveB": "#1a4a8c", "BestFive": "#1b9e77", "BestSix": "#e0602a"}
for t, c in cols.items():
    try:
        x, y = float(J[t]["rect_mean"]), float(J[t]["bladder_V30"])
    except ValueError:
        continue
    ax.scatter(x, y, s=60, color=c, zorder=3)
    ax.annotate(J[t]["label"].replace("$^\\circ$", "°"), (x, y), textcoords="offset points", xytext=OFF.get(t, (6, 4)), fontsize=7.5)
ax.set_xlim(18, 36); ax.set_ylim(24, 56)
ax.axhline(30, color="#b00", lw=1, ls="--"); ax.text(ax.get_xlim()[1] - .2, 31.0, "project brief: bladder V30 $\\leq$ 30%", ha="right", color="#b00", fontsize=8)
ax.set_xlabel("rectum mean dose (Gy)"); ax.set_ylabel("bladder V30 outside targets (%)"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(F / "fig_tradeoff.pdf"); plt.close(fig)
# whole-bladder limit on the best 6 beams: proven floor, open range, plans reached
g = json.loads((R / "improve/robust/bladder_goal_K6.json").read_text()); fl = json.loads((R / "improve/robust/bladder_floor_K6.json").read_text())
pts = [(100 * g["free_V30_whole"], g["free_objective"])] + [(100 * v["V30_whole"], v["objective"]) for _, v in sorted(g["limits"].items(), reverse=True) if v["reached"]]
fig, ax = plt.subplots(figsize=(6.2, 3.0)); lo = 100 * fl["floor_V30_whole"]; hi = pts[-1][0]
ax.axvspan(24, lo, color="#b00", alpha=.13, lw=0); ax.axvspan(lo, hi, color="#888", alpha=.13, lw=0)
ax.text((24 + lo) / 2, 39.2, "proven\nimpossible", ha="center", va="center", fontsize=8, color="#800"); ax.text(33, 39.2, "open: no plan found,\nnot ruled out", ha="center", va="center", fontsize=8, color="#444")
ax.axvline(30, color="#b00", lw=1, ls="--"); ax.text(29.8, 37.2, "goal 30%", ha="right", fontsize=8, color="#b00")
ax.plot(*zip(*pts), "o-", color="#e0602a")
for (x, y), off in zip(pts, ((-2, 8), (6, 6), (7, 2), (8, -2))):
    ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=off, fontsize=8, color="#b4481c")
ax.set_xlim(24, 41); ax.set_ylim(36.6, 41.6); ax.set_xlabel("whole-bladder V30 (% above 30 Gy)"); ax.set_ylabel("objective (lower is better)"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(F / "fig_bladder.pdf"); plt.close(fig)
# rectal limit on three beam sets
IM = R / "improve"; rd = lambda q: json.loads((IM / q).read_text()); two = rd("dvc2/verified_table.json")
eqv = [(100 * .18685, J["easy"])] + [(100 * q["V50"], q["objective"]) for q in rd("dvc/verified_table.json") if q["ok"] and "stB" not in q["file"]]
new = [(100 * q["V50"], q["objective"]) for q in rd("dvc3/alpha_table_B.json")["rows"] if q.get("objective") is not None]
old = [(100 * q["V50"], q["objective"]) for q in two["B"] if all(abs(100 * q["V50"] - v) > .005 for v, _ in new)]
fig, ax = plt.subplots(figsize=(6.2, 3.1))
for lab, pts, col in (("Equispaced 5 beams", eqv, "#52514e"), ("Proven best 5 (36$^\\circ$ grid)", [(100 * q["V50"], q["objective"]) for q in two["A"]], "#7fb2ea"), ("Best found 5", old + new, "#1b9e77")):
    ax.plot(*zip(*sorted(pts, reverse=True)), "o-", ms=4, lw=1.4, color=col, label=lab)
ax.invert_xaxis(); ax.set_xlabel("rectum V50 outside targets (%), tighter to the right"); ax.set_ylabel("objective (lower is better)")
ax.legend(frameon=False, fontsize=8, loc="center left"); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(F / "fig_dvc.pdf"); plt.close(fig)
print("figures written to", F)
