"""Vector figures for the report that need the dose matrices: dose maps with beam directions, and DVHs.
Nothing is optimised: each saved plan is reloaded and its dose recomputed.
    usage: .venv/bin/python scripts/18_report_figures.py   -> report/figs/fig_dose.pdf, fig_dvh.pdf, results/bladder_by_slice.csv
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src import config, problem
F = ROOT / "report/figs"; R = ROOT / "results"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIX Two Text", "STIXGeneral"],
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": .7})
PLANS = [("Easy: 5 equispaced beams", "easy_solution.npz", [0, 72, 144, 216, 288], "#52514e"),
         ("Proven best 5 (36° grid)", "enum/best_K5.npz", [108, 144, 180, 216, 252], "#7fb2ea"),
         ("Proven best 5 (18° grid)", "improve/cert18b/best_K5.npz", [90, 126, 180, 198, 234], "#1a4a8c"),
         ("Best found 5", "improve/global/best_K5.npz", [90, 126, 172, 190, 240], "#1b9e77"),
         ("Best found 6", "improve/global/best_K6.npz", [84, 112, 130, 172, 190, 238], "#e0602a")]
P0 = problem.build("prostate", config.PROSTATE_5); raw, out = P0.sets("raw"), P0.sets("disjoint"); vol = lambda d: problem.reshape_volume(d, P0.grid)
dose, inten = [], []
for _, f, a, _ in PLANS:
    P = problem.build("prostate", a); x = np.load(R / f)["x"]; dose.append(P.dose(x))
    n = np.cumsum([0] + [problem.build("prostate", [b]).n_beamlets for b in a]); inten.append([x[n[i]:n[i + 1]].sum() for i in range(len(a))])


def mask(idx):
    m = np.zeros(P0.n_voxels, bool); m[idx] = True; return vol(m)


M = {k: mask(raw[k]) for k in ("PTV_68", "PTV_56", "Rectum", "Bladder", "BODY")}; Bout = mask(out["Bladder"]); V = [vol(d) for d in dose]
with open(R / "bladder_by_slice.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["slice", "bladder_voxels_outside_targets"] + [p[0] for p in PLANS])
    for z in np.flatnonzero(Bout.any((0, 1))): w.writerow([z, int(Bout[:, :, z].sum())] + [f"{X[:, :, z][Bout[:, :, z]].mean():.2f}" for X in V])

# ------------------------------------------------------------ dose maps: two slices, three plans and one difference
COL = {"PTV_68": "#ffffff", "PTV_56": "#9be7ff", "Rectum": "#39ff88", "Bladder": "#ffd21f"}
zs = [(44, "Through the bladder"), (57, "Through the centre of PTV$_{68}$")]
body = M["BODY"] | M["PTV_68"] | M["PTV_56"]; b = np.nonzero(body[:, :, 44] | body[:, :, 57]); r0, r1, c0, c1 = b[0].min(), b[0].max(), b[1].min(), b[1].max()
tgt = np.nonzero(M["PTV_68"]); cy, cx = tgt[0].mean(), tgt[1].mean()
fig, ax = plt.subplots(2, 4, figsize=(7.3, 3.75)); show = [0, 3, 4]
for i, (z, lab) in enumerate(zs):
    for j in range(4):
        A = ax[i, j]; A.set_axis_off(); outside = ~body[:, :, z]
        if j < 3: im = A.imshow(np.ma.masked_where(outside, V[show[j]][:, :, z]), cmap="inferno", vmin=0, vmax=75, interpolation="nearest")
        else: di = A.imshow(np.ma.masked_where(outside, (V[3] - V[0])[:, :, z]), cmap="RdBu_r", vmin=-60, vmax=60, interpolation="nearest")
        for k, col in COL.items():
            if M[k][:, :, z].any(): A.contour(M[k][:, :, z], [.5], colors=["#111111" if j == 3 and k == "PTV_68" else {"PTV_56": "#0077aa", "Rectum": "#008a3c", "Bladder": "#b88600"}.get(k, col) if j == 3 else col], linewidths=.9)
        if j < 3:                                                         # arrows: direction each beam comes from, width ~ intensity
            s = show[j]; a0, a1 = (c1 - c0) / 2 + 9, (r1 - r0) / 2 + 9
            for g, q in zip(PLANS[s][2], inten[s]):
                t = np.deg2rad(g); dx, dy = np.sin(t), -np.cos(t); mx, my = (c0 + c1) / 2, (r0 + r1) / 2
                lam = np.linspace(0, 200, 2001); px, py = cx + lam * dx, cy + lam * dy
                e = np.flatnonzero((np.abs(px - mx) > a0 - 5) | (np.abs(py - my) > a1 - 5))[0]
                A.annotate("", (px[e], py[e]), (px[e] + 13 * dx, py[e] + 13 * dy), arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.3", color=PLANS[s][3], lw=.6 + q / 1.3e5, shrinkA=0, shrinkB=0), annotation_clip=False)
        A.set_xlim(c0 - 17, c1 + 17); A.set_ylim(r1 + 17, r0 - 17)
        if i == 0: A.set_title(["Easy plan (5 beams)", "Best found, 5 beams", "Best found, 6 beams", "Best 5 minus easy"][j], fontsize=8.5, pad=2)
    ax[i, 0].text(-.03, .5, lab, transform=ax[i, 0].transAxes, rotation=90, va="center", ha="center", fontsize=8)
fig.subplots_adjust(left=.03, right=.995, top=.94, bottom=.16, wspace=.02, hspace=.02)
c = fig.colorbar(im, cax=fig.add_axes([.07, .085, .26, .022]), orientation="horizontal"); c.set_label("dose (Gy)", fontsize=7.5, labelpad=1); c.ax.tick_params(labelsize=7, length=2)
c = fig.colorbar(di, cax=fig.add_axes([.765, .085, .21, .022]), orientation="horizontal", ticks=[-60, -30, 0, 30, 60]); c.set_label("change in dose (Gy)", fontsize=7.5, labelpad=1); c.ax.tick_params(labelsize=7, length=2)
fig.legend([Line2D([], [], color=q, lw=1.8) for q in ("#999999", "#0aa5d8", "#00b050", "#e0b000")], ["PTV$_{68}$ (white on dose)", "PTV$_{56}$", "Rectum", "Bladder"], loc="lower center", bbox_to_anchor=(.55, .0), ncol=2, frameon=False, fontsize=7.5)
fig.savefig(F / "fig_dose.pdf", dpi=300); plt.close(fig)

# ------------------------------------------------------------ DVH
fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.55), sharey=True); g = np.linspace(0, 80, 641)
for A, (k, title, goal) in zip(ax, (("Rectum", "Rectum", (50, 50)), ("Bladder", "Bladder", (30, 30)), ("PTV_68", "Target PTV$_{68}$", None))):
    for (lab, _, _, col), d in zip(PLANS, dose):
        s = np.sort(d[out[k]]); A.plot(g, 100 * (1 - np.searchsorted(s, g, side="left") / len(s)), color=col, lw=1.4, ls="--" if lab.startswith("Easy") else "-", label=lab)
    A.set_title(title, fontsize=9); A.set_xlabel("dose (Gy)"); A.set_xlim(0 if k != "PTV_68" else 60, 80); A.set_ylim(0, 102); A.grid(alpha=.25, lw=.5)
    if goal: A.plot(*goal, "v", color="#b00", ms=6, zorder=5); A.annotate(f"goal: V{goal[0]} $\\leq$ {goal[1]}%", goal, xytext=(44, 78) if k == "Bladder" else (44, 62), textcoords="data", fontsize=7.5, color="#b00", arrowprops=dict(arrowstyle="-", color="#b00", lw=.6))
    else: A.axvline(68, color="#b00", lw=.8, ls=":"); A.text(67.7, 8, "prescribed 68 Gy", rotation=90, ha="right", fontsize=7.5, color="#b00")
ax[0].set_ylabel("volume receiving at\nleast this dose (%)"); h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7.3, columnspacing=1.2, handlelength=1.8); fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(F / "fig_dvh.pdf"); plt.close(fig)
