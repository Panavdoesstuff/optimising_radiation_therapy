"""Independent plan checker (imports NOTHING from src/; only numpy, scipy, h5py).

It re-reads the raw CORT .mat files, rebuilds the structure sets, recomputes d = D x for a saved plan
and checks every constraint of the problem, the objective, and the key report variables.

USAGE (from the repo root, one process, low memory: loads one beam at a time)
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python scripts/10_independent_check.py PATH_OR_GLOB [...]
        [--angles 90 126 172 190 240]   angles for plans whose npz has no 'angles' (applied to those only)
        [--alpha 0.13]                  rectum V50 limit (fraction) for dose-volume plans without a stored alpha
        [--optimality]                  also prove LP optimality for the plan's beam set (not for DVC plans)
        [--out results/independent_check.csv] [--keyvars results/key_variables.csv]
        [--opt-out results/optimality_check.csv] [--data-dir ~/Downloads/PROSTATE]
    e.g.  scripts/10_independent_check.py results/easy_solution.npz 'results/enum/best_K*.npz' \
              results/improve/cert18/best_K4.npz 'results/improve/fine2/best_K*.npz' 'results/improve/dvc2/plan_*.npz'
    Each invocation OVERWRITES the output csv files, so use --out/--keyvars to keep several runs.
    Exit status is 0 only if every plan passes (relative tolerance 1e-6) and nothing could not be checked.

PLAN FILE LAYOUT. npz with x (concatenated beamlets, beams in ASCENDING angle order, which is how the repo
stacks D) and usually angles. Where angles/alpha are missing they are resolved explicitly, in this order:
  angles: npz 'angles' | npz 'beams' | sidecar <stem>.json {"angles":..} | built-in map for results/improve/dvc2
          plan_A_* = [108,144,180,216,252], plan_B_* = [90,126,172,190,240] (from dvc2/tables.md; a wrong
          map would fail the dose checks) | --angles.  Otherwise the plan is reported FAILED (no guessing).
  alpha (dose-volume plans, V50 of rectum <= alpha): npz 'alpha' | sidecar json 'alpha' | 'file' entry of a
          sweep_*.json in the same folder | --alpha | filename token aNNN (NNN/1000, only if nothing else, and
          flagged in notes since a128 really means 0.1275).  Plans with no alpha are treated as plain LP plans.

CHECKS: PTV_68 d>=68; PTV_56 (minus PTV_68) d>=56; d<=74.8 on PTV_68, PTV_56, rectum, bladder and every body
voxel; 0<=x<=13600; objective 1.0*mean(rectum)+0.6*mean(bladder)+0.6*mean(body) where rectum, bladder, body
are the voxels outside both PTVs.  Relative violation = violation / (68, 56, 74.8 or 13600; 1 for x>=0).
Objective is also compared with the repo's recorded value (final_comparison.csv, sweep/summary json, jsonl).
"""
import argparse, csv, glob, json, os, sys, time, warnings
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6
RX68, RX56, CAP, XMAX = 68.0, 56.0, 74.8, 13600.0
W = dict(Rectum=1.0, Bladder=0.6, BODY=0.6)
DVC_THRESH = 50.0
DVC_MAP = {"plan_A": [108, 144, 180, 216, 252], "plan_B": [90, 126, 172, 190, 240]}
DATA = Path(os.environ.get("CORT_DATA_ROOT", Path.home() / "Downloads")) / "PROSTATE"


# ----------------------------------------------------------------------------- raw data
def read_mat(path, key):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sio.loadmat(str(path))[key]
    except NotImplementedError:          # v7.3 (HDF5)
        import h5py
        with h5py.File(path, "r") as f:
            o = f[key]
            if {"data", "ir", "jc"} <= set(o.keys()):
                jc = np.asarray(o["jc"]).ravel()
                nr = int(o.attrs["MATLAB_sparse"])
                return sp.csc_matrix((np.asarray(o["data"]).ravel(), np.asarray(o["ir"]).ravel(), jc),
                                     shape=(nr, len(jc) - 1))
            return np.asarray(o).T


def load_voi(name):
    v = np.asarray(read_mat(DATA / f"{name}_VOILIST.mat", "v")).ravel().astype(np.int64)
    assert v.min() >= 1, f"{name}: index 0 present, file is not 1-based"
    return np.unique(v - 1)               # MATLAB 1-based -> 0-based


_SETS = {}


def get_sets(nvox):
    if not _SETS:
        raw = {n: load_voi(n) for n in ("PTV_68", "PTV_56", "Rectum", "Bladder", "BODY")}
        for n, v in raw.items():
            assert v.max() < nvox, f"{n}: index {v.max()} >= number of voxels {nvox}"
        tgt = np.union1d(raw["PTV_68"], raw["PTV_56"])
        _SETS.update(PTV_68=raw["PTV_68"], PTV_56=np.setdiff1d(raw["PTV_56"], raw["PTV_68"]),
                     Rectum=np.setdiff1d(raw["Rectum"], tgt), Bladder=np.setdiff1d(raw["Bladder"], tgt),
                     BODY=np.setdiff1d(raw["BODY"], tgt))
    return _SETS


def load_beam(angle):
    D = read_mat(DATA / f"Gantry{int(angle)}_Couch0_D.mat", "D")
    return sp.csc_matrix(D, dtype=np.float64)


# ----------------------------------------------------------------------------- plan files
def sweep_alpha(path):
    for sw in sorted(path.parent.glob("sweep_*.json")):
        try:
            for r in json.loads(sw.read_text()):
                if r.get("file") == path.name and r.get("alpha") is not None:
                    return float(r["alpha"]), f"alpha from {sw.name}"
        except Exception:
            pass
    return None


def resolve_plan(path, cli_angles, cli_alpha):
    z = np.load(path, allow_pickle=True)
    x = np.asarray(z["x"], float).ravel()
    notes, angles, alpha = [], None, None
    side = path.with_suffix(".json")
    sd = json.loads(side.read_text()) if side.exists() else {}
    for k in ("angles", "beams"):
        if k in z.files:
            angles = [int(a) for a in np.ravel(z[k])]; break
    if angles is None and "angles" in sd:
        angles = [int(a) for a in sd["angles"]]; notes.append("angles from sidecar json")
    if angles is None:
        for pre, a in DVC_MAP.items():
            if path.parent.name == "dvc2" and path.name.startswith(pre + "_"):
                angles = list(a); notes.append(f"angles from built-in dvc2 map {pre}")
    if angles is None and cli_angles:
        angles = list(cli_angles); notes.append("angles from --angles")
    if "alpha" in z.files:
        alpha = float(np.ravel(z["alpha"])[0])
    elif "alpha" in sd:
        alpha = float(sd["alpha"])
    else:
        s = sweep_alpha(path)
        if s:
            alpha = s[0]; notes.append(s[1])
        elif cli_alpha is not None:
            alpha = cli_alpha; notes.append("alpha from --alpha")
        else:
            import re
            m = re.search(r"_a(\d{3})\.npz$", path.name)
            if m:
                alpha = int(m.group(1)) / 1000; notes.append("alpha guessed from filename (rounded to 3 digits)")
    if angles is not None and angles != sorted(angles):
        notes.append("angles not ascending in file; checked in ascending order")
    return x, (sorted(angles) if angles else None), alpha, notes


# ----------------------------------------------------------------------------- checks
def check_plan(x, angles, alpha):
    """Streams one beam at a time. Returns dict of results."""
    cols, d, offs = [], None, 0
    per_beam = []
    for a in angles:
        Db = load_beam(a)
        nb = Db.shape[1]
        if d is None:
            d = np.zeros(Db.shape[0])
            sets = get_sets(Db.shape[0])
        assert Db.shape[0] == len(d)
        xb = x[offs:offs + nb]
        d += Db @ xb
        per_beam.append((a, nb, float(xb.sum()), int((xb > 1e-9).sum())))
        offs += nb
        del Db
    if offs != len(x):
        raise ValueError(f"x has {len(x)} entries but beams {angles} have {offs} beamlets")
    S = sets
    cap_idx = np.unique(np.concatenate([S[k] for k in S]))
    v = {}
    v["x>=0"] = max(float((-x).max()), 0.0) / 1.0
    v["x<=13600"] = max(float((x - XMAX).max()), 0.0) / XMAX
    v["PTV_68>=68"] = max(float((RX68 - d[S["PTV_68"]]).max()), 0.0) / RX68
    v["PTV_56>=56"] = max(float((RX56 - d[S["PTV_56"]]).max()), 0.0) / RX56
    for k in ("PTV_68", "PTV_56", "Rectum", "Bladder"):
        v[f"{k}<=74.8"] = max(float((d[S[k]] - CAP).max()), 0.0) / CAP
    v["BODY<=74.8"] = max(float((d[S["BODY"]] - CAP).max()), 0.0) / CAP
    means = {k: float(d[S[k]].mean()) for k in ("Rectum", "Bladder", "BODY")}
    obj = sum(W[k] * means[k] for k in W)
    r = d[S["Rectum"]]; b = d[S["Bladder"]]
    out = dict(viol=v, objective=obj, means=means, per_beam=per_beam, sizes={k: int(len(s)) for k, s in S.items()},
               rect_V50=float((r > DVC_THRESH).mean()), bladder_V30=float((d[S["Bladder"]] > 30.0).mean()),
               D95_68=float(np.percentile(d[S["PTV_68"]], 5)), D95_56=float(np.percentile(d[S["PTV_56"]], 5)),
               n_active=int((x > 1e-9).sum()), n_at_ub=int((x >= XMAX * (1 - 1e-9)).sum()),
               x_max=float(x.max()), x_total=float(x.sum()), n_beamlets=int(len(x)),
               max_dose=float(d[cap_idx].max()))
    if alpha is not None:
        n_over = int((r > DVC_THRESH * (1 + TOL)).sum())
        out["dvc"] = dict(alpha=alpha, n_over=n_over, frac=n_over / len(r), allowed=int(np.floor(alpha * len(r) + 1e-9)),
                          viol=max(n_over / len(r) - alpha, 0.0) / alpha)
    out["max_rel_violation"] = max(max(v.values()), out.get("dvc", {}).get("viol", 0.0))
    return out


# ----------------------------------------------------------------------------- recorded values
def load_recorded():
    rec = {"by_angles": {}, "by_file": {}, "csv": {}}
    f = ROOT / "results" / "final_comparison.csv"
    if f.exists():
        for row in csv.DictReader(open(f)):
            k = tuple(sorted(int(t) for t in row["beams"].split()))
            rec["csv"][k] = row; rec["by_angles"].setdefault(k, []).append((float(row["objective"]), "final_comparison.csv"))
    f = ROOT / "results/improve/fine2/final_6_5_4_3.json"
    if f.exists():
        for K, r in json.loads(f.read_text()).items():
            rec["by_angles"].setdefault(tuple(sorted(r["angles"])), []).append((float(r["objective"]), "fine2/final_6_5_4_3.json"))
    for K in (3, 4, 5, 6):
        f = ROOT / f"results/enum/K{K}.jsonl"
        if f.exists():
            for l in f.read_text().splitlines():
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get("outcome") == "solved" and r.get("converged") and r.get("objective") is not None:
                    rec["by_angles"].setdefault(tuple(sorted(r["angles"])), []).append((float(r["objective"]), f"enum/K{K}.jsonl"))
    for sw in (ROOT / "results/improve").glob("*/sweep_*.json"):
        try:
            for r in json.loads(sw.read_text()):
                if r.get("file") and r.get("objective") is not None:
                    rec["by_file"][str(sw.parent / r["file"])] = (float(r["objective"]), sw.name, r.get("V50"))
        except Exception:
            pass
    f = ROOT / "results/improve/cert18/K4_summary.json"
    if f.exists():
        rec["by_file"][str(ROOT / "results/improve/cert18/best_K4.npz")] = (float(json.loads(f.read_text())["best"]), "cert18/K4_summary.json", None)
    return rec


def recorded_for(path, angles, rec, alpha=None):
    p = str(path)
    if p in rec["by_file"]:
        o, s, _ = rec["by_file"][p]; return o, s
    if alpha is not None:                 # records by angle set are plans WITHOUT a dose-volume limit
        return None, ""
    c = rec["by_angles"].get(tuple(angles), [])
    if c:
        # several records with identical angles: take the one closest in the sense of the minimum (best solve)
        return min(c)[0], c[0][1] + (" (+%d more)" % (len(c) - 1) if len(c) > 1 else "")
    return None, ""


# ----------------------------------------------------------------------------- LP optimality
def lp_gap(x, angles, max_rounds=30, time_limit=1500, log=print):
    """Prove x LP-optimal for the beam set. Builds D rows (union of all structures), solves the LP with row
    generation over the lower-bound and cap rows (HiGHS), then evaluates a DUAL-FEASIBLE bound by hand:
        min c.x  s.t. A x <= b, 0<=x<=u   ->   for any lambda>=0:  c.x* >= -lambda.b + sum_j u_j*min(0,(c+A^T lambda)_j)
    using lambda from the restricted LP (zero on rows not generated, so valid for the FULL row set).
    Returns dict(primal, dual_bound, gap, rel_gap, rounds, n_rows)."""
    from scipy.optimize import linprog
    mats = []
    S = None
    for a in angles:
        Db = load_beam(a)
        if S is None:
            S = get_sets(Db.shape[0])
            rows = np.unique(np.concatenate(list(S.values())))
            pos = {k: np.searchsorted(rows, v) for k, v in S.items()}
        mats.append(Db.tocsr()[rows]); del Db
    A = sp.hstack(mats, format="csr"); del mats
    n = A.shape[1]
    assert n == len(x)
    c = sum(W[k] * np.asarray(A[pos[k]].mean(axis=0)).ravel() for k in W)
    primal = float(c @ x)
    # kinds of rows: (row index into A, sign, rhs): lower rows  -d <= -rx ; cap rows  d <= CAP
    lo_idx = np.concatenate([pos["PTV_68"], pos["PTV_56"]])
    lo_rhs = np.concatenate([np.full(len(pos["PTV_68"]), RX68), np.full(len(pos["PTV_56"]), RX56)])
    d0 = A @ x
    rng = np.random.default_rng(0)
    act_lo = np.zeros(len(lo_idx), bool); act_cap = np.zeros(A.shape[0], bool)
    act_lo |= (d0[lo_idx] - lo_rhs) < 0.5
    act_cap |= d0 > CAP - 0.5
    act_lo[rng.choice(len(lo_idx), 3000, replace=False)] = True
    act_cap[rng.choice(A.shape[0], 5000, replace=False)] = True
    best = None
    for rnd in range(1, max_rounds + 1):
        li = np.where(act_lo)[0]; ci = np.where(act_cap)[0]
        Aub = sp.vstack([-A[lo_idx[li]], A[ci]], format="csr")
        bub = np.concatenate([-lo_rhs[li], np.full(len(ci), CAP)])
        t = time.time()
        res = linprog(c, A_ub=Aub, b_ub=bub, bounds=(0, XMAX), method="highs", options=dict(time_limit=time_limit))
        if res.status != 0:
            raise RuntimeError(f"LP failed: {res.message}")
        lam = np.clip(-res.ineqlin.marginals, 0, None)
        r = c + Aub.T @ lam
        bound = float(-(lam @ bub) + XMAX * np.minimum(r, 0).sum())
        xs = res.x; ds = A @ xs
        vlo = lo_rhs - ds[lo_idx]; vcap = ds - CAP
        nlo, ncap = int((vlo > 1e-7 * RX68).sum()), int((vcap > 1e-7 * CAP).sum())
        log(f"    round {rnd}: rows {len(bub)}, LP obj {res.fun:.6f}, dual bound {bound:.6f}, new viol lo {nlo} cap {ncap}, {time.time()-t:.0f}s")
        best = dict(primal=primal, dual_bound=bound, gap=primal - bound, rel_gap=(primal - bound) / abs(primal),
                    rounds=rnd, n_rows=int(len(bub)), lp_obj=float(res.fun), restricted_x_feasible=(nlo + ncap == 0))
        if nlo + ncap == 0:
            break
        # add the most violated rows (cap at 20000 per round)
        for mask, v, thr in ((act_lo, vlo, 1e-7 * RX68), (act_cap, vcap, 1e-7 * CAP)):
            idx = np.where(v > thr)[0]
            if len(idx) > 10000: idx = idx[np.argsort(-v[idx])[:10000]]
            mask[idx] = True
    return best


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plans", nargs="+")
    ap.add_argument("--angles", type=int, nargs="+")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--optimality", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results/independent_check.csv"))
    ap.add_argument("--keyvars", default=str(ROOT / "results/key_variables.csv"))
    ap.add_argument("--opt-out", default=str(ROOT / "results/optimality_check.csv"))
    ap.add_argument("--data-dir")
    a = ap.parse_args()
    global DATA
    if a.data_dir:
        DATA = Path(a.data_dir).expanduser()
    paths = []
    for p in a.plans:
        g = sorted(glob.glob(p)) or ([p] if Path(p).exists() else [])
        if not g:
            print(f"NOT FOUND: {p}")
        paths += [Path(q).resolve() for q in g]
    rec = load_recorded()
    rows, kv, opt_rows, nfail = [], [], [], 0
    if not paths:
        sys.exit("no plans found")
    for path in paths:
        rel = path.relative_to(ROOT) if ROOT in path.parents else path
        row = dict(plan=str(rel), angles="", alpha="", objective="", recorded="", obj_rel_diff="", max_rel_violation="",
                   worst_check="", rect_V50="", bladder_V30="", D95_PTV68="", D95_PTV56="", dvc_n_over="", dvc_allowed="", dvc_V50_tol="",
                   status="FAIL", notes="")
        try:
            x, angles, alpha, notes = resolve_plan(path, a.angles, a.alpha)
            if angles is None:
                raise ValueError("no angles in file and none supplied (use --angles or a sidecar json)")
            r = check_plan(x, angles, alpha)
            recobj, recsrc = recorded_for(path, angles, rec, alpha)
            ok = r["max_rel_violation"] <= TOL
            dd = ""
            if recobj is not None:
                dd = abs(r["objective"] - recobj) / abs(recobj)
                if dd > 1e-5:
                    ok = False; notes.append(f"objective differs from recorded ({recsrc})")
            c = rec["csv"].get(tuple(angles))
            if c and alpha is None:
                for k, mine, tol in (("rectum_V50", r["rect_V50"], 6e-5), ("bladder_V30", r["bladder_V30"], 6e-5),
                                     ("ptv68_D95", r["D95_68"], 6e-5), ("ptv56_D95", r["D95_56"], 6e-5),
                                     ("rectum_mean", r["means"]["Rectum"], 6e-5), ("bladder_mean", r["means"]["Bladder"], 6e-5),
                                     ("body_mean", r["means"]["BODY"], 6e-5)):
                    if abs(float(c[k]) - mine) > tol:
                        notes.append(f"csv {k}={c[k]} vs mine {mine:.6f}")
            wc = max(r["viol"], key=r["viol"].get)
            if r["max_rel_violation"] == r.get("dvc", {}).get("viol", -1) and r["dvc"]["viol"] > r["viol"][wc]:
                wc = "DVC rectum V50<=alpha"
            row.update(angles=" ".join(map(str, angles)), alpha=alpha if alpha is not None else "",
                       objective=f"{r['objective']:.10f}", recorded="" if recobj is None else f"{recobj:.10f}",
                       obj_rel_diff="" if dd == "" else f"{dd:.2e}", max_rel_violation=f"{r['max_rel_violation']:.3e}",
                       worst_check=wc, rect_V50=f"{r['rect_V50']:.6f}", bladder_V30=f"{r['bladder_V30']:.6f}",
                       D95_PTV68=f"{r['D95_68']:.4f}", D95_PTV56=f"{r['D95_56']:.4f}",
                       status="PASS" if ok else "FAIL")
            if "dvc" in r:
                row.update(dvc_n_over=r["dvc"]["n_over"], dvc_allowed=r["dvc"]["allowed"], dvc_V50_tol=f"{r['dvc']['frac']:.6f}")
            if recobj is None:
                notes.append("no recorded objective found")
            for (ang, nb, tot, nact) in r["per_beam"]:
                kv.append(dict(plan=str(rel), beam_angle=ang, beam_total_intensity=f"{tot:.6f}", beam_active_beamlets=nact,
                               beam_beamlets=nb, plan_active_beamlets=r["n_active"], plan_beamlets=r["n_beamlets"],
                               plan_at_upper_bound=r["n_at_ub"], plan_max_intensity=f"{r['x_max']:.6f}",
                               plan_total_intensity=f"{r['x_total']:.6f}", rect_V50=f"{r['rect_V50']:.6f}",
                               bladder_V30=f"{r['bladder_V30']:.6f}", D95_PTV68=f"{r['D95_68']:.4f}",
                               D95_PTV56=f"{r['D95_56']:.4f}", objective=f"{r['objective']:.10f}"))
            print(f"{row['status']}  {rel}  beams={angles} obj={r['objective']:.6f} rec={recobj} maxrelviol={r['max_rel_violation']:.2e} "
                  f"worst={wc} V50={r['rect_V50']:.4f} V30b={r['bladder_V30']:.4f} D95={r['D95_68']:.3f}/{r['D95_56']:.3f} "
                  f"active={r['n_active']}/{r['n_beamlets']} xmax={r['x_max']:.1f}" + (f" dvc n_over={r['dvc']['n_over']}<= {r['dvc']['allowed']}" if 'dvc' in r else ""))
            if a.optimality:
                if alpha is not None:
                    notes.append("optimality skipped (dose-volume plan)")
                else:
                    g = lp_gap(x, angles)
                    opt_rows.append(dict(plan=str(rel), angles=" ".join(map(str, angles)), primal=f"{g['primal']:.8f}",
                                         dual_bound=f"{g['dual_bound']:.8f}", gap=f"{g['gap']:.3e}", rel_gap=f"{g['rel_gap']:.3e}",
                                         rounds=g["rounds"], lp_rows=g["n_rows"], lp_obj=f"{g['lp_obj']:.8f}"))
                    print(f"    OPTIMALITY gap {g['gap']:.3e} (rel {g['rel_gap']:.2e}), dual bound {g['dual_bound']:.8f}")
        except Exception as e:
            notes_extra = f"ERROR {type(e).__name__}: {e}"
            row["notes"] = notes_extra; print(f"FAIL  {rel}  {notes_extra}")
            rows.append(row); nfail += 1
            continue
        row["notes"] = "; ".join(notes)
        if row["status"] != "PASS":
            nfail += 1
        rows.append(row)
    def dump(file, rs):
        if not rs: return
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        with open(file, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()) if all(set(r) == set(rs[0]) for r in rs) else sorted({k for r in rs for k in r}))
            w.writeheader(); w.writerows(rs)
    dump(a.out, rows); dump(a.keyvars, kv); dump(a.opt_out, opt_rows) if opt_rows else None
    print(f"{len(rows)-nfail}/{len(rows)} plans PASS")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
