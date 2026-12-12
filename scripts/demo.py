"""End-to-end demo on the synthetic phantom: the whole method in about a minute, with no data.

Runs the same solver code as the CORT pipeline (src/easy_lp, hard_bao, hard_dvc, verify) on the
phantom from src/phantom.py:

  1. Easy LP on 5 equispaced beams, without and with the normal-tissue cap (row generation)
  2. Exact beam selection by enumeration on a 36° grid (K = 2..6), plus the all-beam bound
  3. The big-M MILP on the same grid, and its LP relaxation (why it is weak)
  4. Fine-angle (2°) coordinate descent from the best 5-beam plan (best found, not certified)
  5. Rectal dose-volume limit by fix-and-resolve on the chosen beams (upper bounds)
  6. Independent re-verification of every plan, figures and a short report

Outputs: results/demo/  (summary.json, REPORT.md, demo_*.png). Phantom numbers are not CORT numbers.
Usage:  python scripts/demo.py            (FAST=1 for a shorter run, used by CI)
"""
import itertools, json, os, sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from src import config, phantom, easy_lp, hard_bao, hard_dvc, verify, plots
from src.solvers import solve_mip

warnings.simplefilter("ignore")
FAST = os.environ.get("FAST") == "1"
OUT = config.RESULTS_DIR / "demo"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
GRID36 = list(range(0, 360, 36))
EASY_BEAMS = [0, 72, 144, 216, 288]
K_VALUES = [3, 4, 5] if FAST else [2, 3, 4, 5, 6]
V_T = 30.0                     # Gy, rectal dose-volume threshold (phantom scale)


def say(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def exact_lp(ph, angles, spec):
    """Exact LP over these beams: body cap by row generation over the full phantom."""
    red = ph.reduced(sorted(angles))
    r = hard_bao.rowgen_restricted(red, spec, ph.sets_disjoint, list(range(len(red.angles))), verbose=False)
    if r["success"]:
        r["angles"] = red.angles
    return r


def check(ph, angles, x, spec, solver_obj=None, dvcs=()):
    P = ph.problem(sorted(angles))
    v = verify.verify(P, ph.sets_disjoint, spec, x, solver_objective=solver_obj, dvcs=dvcs)
    assert v["all_ok"], f"plan on {angles} failed verification: {v['checks']}"
    return P, v


def vfrac(d, S, t):
    return float((d[S] > t * (1 + 1e-6)).mean())


# ------------------------------------------------------------------ 0. phantom
ph = phantom.build()
sets = ph.sets_disjoint
spec = easy_lp.Spec()
say(f"phantom: {phantom.NX}x{phantom.NY} voxels, {len(ph.beams)} beams, "
    + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
S = dict(phantom={k: int(len(v)) for k, v in sets.items()}, fast=FAST)

# ------------------------------------------------------------------ 1. easy LP
P5 = ph.problem(EASY_BEAMS)
res = {}
for cap in (False, True):
    sp_ = easy_lp.Spec(body_cap=cap)
    r = easy_lp.solve_lp_rowgen(P5, sp_, sets, verbose=False)
    assert r["success"] and r["converged"]
    x = r["x"][:P5.n_beamlets]
    _, v = check(ph, EASY_BEAMS, x, sp_, r["objective"])
    d = P5.dose(x)
    res[cap] = dict(objective=r["objective"], x=x, d=d, rounds=len(r["rowgen"]), body_rows=int(len(r["body_rows"])),
                    max_body=float(d[sets["BODY"]].max()), duality_gap=r["duality_gap"])
easy = res[True]
S["easy"] = {("with_cap" if k else "no_cap"): {kk: vv for kk, vv in v.items() if kk not in ("x", "d")}
             for k, v in res.items()}
S["easy"]["price_of_cap"] = easy["objective"] / res[False]["objective"] - 1
say(f"easy LP: {res[False]['objective']:.3f} without cap (max body {res[False]['max_body']:.1f} Gy), "
    f"{easy['objective']:.3f} with cap ({easy['rounds']} rounds, {easy['body_rows']}/{len(sets['BODY'])} body rows)")

# ------------------------------------------------------------------ 2. exact beam selection
red = ph.reduced(GRID36)
allb = hard_bao.rowgen_restricted(red, spec, sets, list(range(len(GRID36))), verbose=False)
enum = {}
for K in K_VALUES:
    best, n_inf, n = None, 0, 0
    for c in itertools.combinations(range(len(GRID36)), K):
        n += 1
        r = hard_bao.rowgen_restricted(red, spec, sets, list(c), verbose=False)
        if not r["success"]:
            n_inf += 1
            continue
        if best is None or r["objective"] < best["objective"]:
            best = r
    angles = [GRID36[b] for b in best["beams"]]
    x = best["x"][np.isin(red.beam_of_column, best["beams"])]
    check(ph, angles, x, spec, best["objective"])
    enum[K] = dict(objective=best["objective"], angles=angles, subsets=n, infeasible=n_inf, x=x)
    say(f"enumeration K={K}: {n} subsets, optimum {best['objective']:.3f} at {angles}"
        f" ({best['objective'] / easy['objective'] - 1:+.1%} vs easy)")
S["all_beam_bound_36"] = allb["objective"]
S["enumeration_36"] = {K: {k: v for k, v in e.items() if k != "x"} for K, e in enum.items()}

# ------------------------------------------------------------------ 3. big-M MILP and its relaxation
milp = {}
for K in (3, 5):
    m = hard_bao.solve_bao(red, spec, K, time_limit=60)
    # LP relaxation of the same model (y continuous): the bound branch-and-bound starts from
    nb, n_x = len(GRID36), red.n_beamlets
    A_d, b_d = hard_bao._dose_rows(red, spec)
    import scipy.sparse as sps
    J = np.arange(n_x)
    link = sps.hstack([sps.identity(n_x, format="csr"),
                       sps.csr_matrix((-spec.x_max * np.ones(n_x), (J, red.beam_of_column)), shape=(n_x, nb))])
    card = sps.csr_matrix((np.ones(nb), (np.zeros(nb, int), n_x + np.arange(nb))), shape=(1, n_x + nb))
    A = sps.vstack([sps.hstack([A_d, sps.csr_matrix((A_d.shape[0], nb))]), link, card], format="csr")
    c = np.concatenate([hard_bao._cost(red, spec), np.zeros(nb)])
    lp = solve_mip(c, A, np.concatenate([b_d, np.zeros(n_x), [K]]), np.zeros(n_x + nb),
                   np.concatenate([np.full(n_x, spec.x_max), np.ones(nb)]), np.zeros(n_x + nb))
    y = lp["x"][n_x:]
    milp[K] = dict(milp_objective=m.get("objective"), milp_angles=m.get("angles_selected"), milp_status=m["message"],
                   milp_time=m["solve_time"], enumeration_objective=enum[K]["objective"] if K in enum else None,
                   lp_relaxation=lp["objective"], relaxation_gap=1 - lp["objective"] / enum[K]["objective"],
                   beams_used_by_relaxation=int((y > 1e-6).sum()), sum_y=float(y.sum()))
    say(f"big-M MILP K={K}: {m['message']} {m.get('objective', float('nan')):.3f} in {m['solve_time']:.1f}s; "
        f"LP relaxation {lp['objective']:.3f} uses {milp[K]['beams_used_by_relaxation']} beams")
S["milp_36"] = milp

# ------------------------------------------------------------------ 4. fine-angle coordinate descent (2°)
K = 5
cur = list(enum[K]["angles"]); cur_obj = enum[K]["objective"]
path, n_lp = [cur_obj], 0
steps = (2, 4, 6) if FAST else (2, 4, 6, 8, 10)
improved = True
while improved:
    improved = False
    for i in range(K):
        for s in steps:
            for sign in (-1, 1):
                a = (cur[i] + sign * s) % 360
                if a in cur:
                    continue
                trial = sorted(cur[:i] + [a] + cur[i + 1:])
                r = exact_lp(ph, trial, spec); n_lp += 1
                if r["success"] and r["objective"] < cur_obj - 1e-9:
                    cur, cur_obj, improved = trial, r["objective"], True
                    path.append(cur_obj)
                    break
            if improved:
                break
        if improved:
            break
fine = exact_lp(ph, cur, spec)
fine_x = fine["x"]
check(ph, cur, fine_x, spec, fine["objective"])
S["fine_2deg_K5"] = dict(objective=fine["objective"], angles=cur, path=path, lps=n_lp,
                         vs_easy=fine["objective"] / easy["objective"] - 1)
say(f"fine-angle search K=5: {enum[K]['objective']:.3f} -> {fine['objective']:.3f} at {cur} ({n_lp} LPs)")

# ------------------------------------------------------------------ 5. rectal dose-volume limit
# "At most alpha of the rectum above V_T Gy", by fix-and-resolve (every plan is feasible, so each
# objective is an upper bound). Run on the easy beams and on the best-found beams, tightening alpha
# from the plan's own unconstrained value until the heuristic finds no plan.
P_f = ph.problem(cur)
R = sets["Rectum"]
dvc_sets = [("easy", "Easy (equispaced)", EASY_BEAMS, P5, easy["x"], easy["objective"]),
            ("best5", "Best found 5 (2°)", cur, P_f, fine_x, fine["objective"])]
factors = (0.75, 0.5) if FAST else (0.9, 0.75, 0.6, 0.5, 0.25, 0.0)
dvc, dvc_best = {}, {}
for key, label, angs, P_, x0, obj0 in dvc_sets:
    n0 = int((P_.dose(x0)[R] > V_T * (1 + 1e-6)).sum())
    v0 = n0 / len(R)
    rows = [dict(alpha=v0, objective=obj0, achieved=v0, price=0.0)]
    # distinct allowed voxel counts below the unconstrained one (alpha = count / |rectum|)
    for c in sorted({int(n0 * f) for f in factors if int(n0 * f) < n0}, reverse=True):
        a = (c + 0.5) / len(R)                # floor(a * |R|) == c, without rounding trouble
        b = hard_dvc.fix_and_resolve(P_, spec, sets, [hard_dvc.DVC("Rectum", V_T, a)], x0, n_iter=4, verbose=False)["best"]
        if b is None:
            say(f"{label}: rectal limit V{V_T:g} <= {c / len(R):.1%}: no plan found (heuristic stalled, not a proof)")
            rows.append(dict(alpha=c / len(R), objective=None, achieved=None, price=None))
            break
        check(ph, angs, b["x"], spec, b["objective"], dvcs=[("Rectum", V_T, a)])
        ach = vfrac(P_.dose(b["x"]), R, V_T)
        rows.append(dict(alpha=c / len(R), objective=b["objective"], achieved=ach, price=b["objective"] / obj0 - 1))
        dvc_best[key] = dict(alpha=c / len(R), x=b["x"], objective=b["objective"], P=P_)
        say(f"{label}: rectal limit V{V_T:g} <= {c / len(R):.1%}: objective {b['objective']:.3f} "
            f"({rows[-1]['price']:+.2%}), verified V{V_T:g} = {ach:.1%}")
    dvc[key] = dict(label=label, angles=angs, unconstrained=v0, sweep=rows)
S["rectal_limit"] = dict(threshold_Gy=V_T, beam_sets=dvc)

# ------------------------------------------------------------------ 6. figures
P_c = ph.problem(enum[5]["angles"])
plans = [("easy", "Easy LP: 5 equispaced beams", easy["d"]),
         ("bao", f"Best found 5 beams (2°): {cur}", P_f.dose(fine_x))]
if "easy" in dvc_best:
    db = dvc_best["easy"]
    plans.append(("dvc", f"Easy beams + rectal limit V{V_T:g} ≤ {db['alpha']:.1%}", db["P"].dose(db["x"])))
plots.fig_dvh(OUT / "demo_dvh.png", plans, sets, ["PTV_68", "PTV_56", "Rectum", "Bladder", "BODY"],
              constraints=[("Rectum", V_T, dvc_best["easy"]["alpha"])] if "easy" in dvc_best else (),
              title="Phantom: dose-volume histograms", xmax=80)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
masks = {k: P5.to_volume(1.0, idx)[:, :, 0] > 0 for k, idx in ph.sets_raw.items()}
maps = [("Easy LP (0, 72, 144, 216, 288)", easy["d"], EASY_BEAMS),
        ("Certified best 5 (36° grid)", P_c.dose(enum[5]["x"]), enum[5]["angles"]),
        ("Best found 5 (2°)", P_f.dose(fine_x), cur)]
for ax, (title, d, angs) in zip(axes, maps):
    im = ax.imshow(P5.to_volume(d)[:, :, 0], cmap=plots.SEQ, vmin=0, vmax=spec.d_cap)
    for k, mk in masks.items():
        ax.contour(mk, levels=[0.5], colors=[plots.STRUCT_COLOR[k]], linewidths=1.2)
    c0 = (phantom.NX - 1) / 2
    for g in angs:
        th = np.deg2rad(g)
        ax.annotate("", xy=(c0 + 12 * np.sin(th), c0 - 12 * np.cos(th)),
                    xytext=(c0 + 28 * np.sin(th), c0 - 28 * np.cos(th)),
                    arrowprops=dict(arrowstyle="->", color=plots.INK, lw=1.2))
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlim(2, phantom.NX - 3); ax.set_ylim(phantom.NY - 14, 13)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
fig.colorbar(im, ax=axes, shrink=0.85, label="Dose (Gy)")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=plots.STRUCT_COLOR[k], label=k.replace("_", " ")) for k in masks],
           loc="outside lower center", ncol=len(masks), fontsize=9)
fig.suptitle("Phantom dose maps (arrows: beam directions; 0° is anterior, at the top)")
fig.savefig(OUT / "demo_dose_maps.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.6))
Ks = sorted(enum)
ax.plot(Ks, [enum[k]["objective"] for k in Ks], "o-", color=plots.STRUCT_COLOR["PTV_68"], label="Certified optimum, 36° grid")
ax.plot([5], [fine["objective"]], "s", ms=9, color=plots.STRUCT_COLOR["Rectum"], label="Best found, 2° angles")
ax.axhline(easy["objective"], color=plots.INK2, ls="--", lw=1.2, label="Easy LP (5 equispaced beams)")
ax.axhline(allb["objective"], color=plots.STRUCT_COLOR["PTV_56"], ls=":", lw=1.5, label="All 10 candidates (bound for the 36° grid only)")
ax.set_xlabel("Number of beams K"); ax.set_ylabel("Objective (weighted mean dose, Gy)")
ax.set_xticks(Ks); ax.legend(fontsize=9); ax.set_title("Phantom: price of a beam budget")
fig.tight_layout(); fig.savefig(OUT / "demo_beam_budget.png", dpi=160); plt.close(fig)

# ------------------------------------------------------------------ 7. report
S["runtime_s"] = time.time() - T0
(OUT / "summary.json").write_text(json.dumps(S, indent=2, default=verify._enc))
lines = [
    "# Demo on the synthetic phantom", "",
    "Generated by `scripts/demo.py`. These are phantom numbers, not CORT numbers; they show that the",
    "method runs end to end. Every plan below passed `src/verify.py` (coverage, every cap including",
    "all body voxels, recomputed objective).", "",
    "| Plan | Beams | Objective | vs easy |", "|---|---|---|---|",
    f"| Easy LP, no body cap | {EASY_BEAMS} | {res[False]['objective']:.3f} | (max body dose {res[False]['max_body']:.1f} Gy) |",
    f"| Easy LP, body cap | {EASY_BEAMS} | {easy['objective']:.3f} | — |",
]
for K in Ks:
    lines.append(f"| Certified best {K} (36° grid) | {enum[K]['angles']} | {enum[K]['objective']:.3f} | "
                 f"{enum[K]['objective'] / easy['objective'] - 1:+.1%} |")
lines.append(f"| Best found 5 (2° angles) | {cur} | {fine['objective']:.3f} | {S['fine_2deg_K5']['vs_easy']:+.1%} |")
lines.append(f"| All 10 candidates (bound) | {GRID36} | {allb['objective']:.3f} | "
             f"{allb['objective'] / easy['objective'] - 1:+.1%} |")
lines += ["", "**Big-M MILP vs enumeration (36° grid):**", "",
          "| K | MILP | Enumeration | LP relaxation | Relaxation gap | Beams used by relaxation (Σy) |",
          "|---|---|---|---|---|---|"]
for K, m in milp.items():
    lines.append(f"| {K} | {m['milp_objective']:.3f} ({m['milp_status']}) | {m['enumeration_objective']:.3f} | "
                 f"{m['lp_relaxation']:.3f} | {m['relaxation_gap']:.1%} | {m['beams_used_by_relaxation']} ({m['sum_y']:.2f}) |")
lines += ["", f"**Rectal limit V{V_T:g}** (at most this share of the rectum above {V_T:g} Gy; "
          "fix-and-resolve, so objectives are upper bounds):", "",
          "| Beams | Limit | Objective | Price | Verified share above |", "|---|---|---|---|---|"]
for key, dv in dvc.items():
    for i, row in enumerate(dv["sweep"]):
        lim = "none" if i == 0 else f"{row['alpha']:.1%}"
        if row["objective"] is None:
            lines.append(f"| {dv['label']} | {lim} | no plan found | | |")
        else:
            lines.append(f"| {dv['label']} | {lim} | {row['objective']:.3f} | {row['price']:+.2%} | {row['achieved']:.1%} |")
lines += ["", "Figures: `demo_dvh.png`, `demo_dose_maps.png`, `demo_beam_budget.png`.",
          f"Runtime: {S['runtime_s']:.0f} s."]
(OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
say(f"done -> {OUT.relative_to(config.ROOT)}/ (REPORT.md, summary.json, 3 figures)")
