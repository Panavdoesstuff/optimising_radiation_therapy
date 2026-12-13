#!/usr/bin/env python3
"""Generate report/numbers.tex (LaTeX macros) and report/numbers.json from the result files.

Reads only small json/csv/npz-free files; never loads dose matrices and never runs a solver.
Rules:
  * a new best-found plan (results/improve/global/final.json) replaces the current one (results/improve/fine2)
    only if it is marked verified AND its objective is strictly lower;
  * a certificate on the 18-degree grid for K=5,6 (results/improve/cert18b/K{K}_summary.json) is accepted only if
    the subset counts add up to C(20,K) with nothing unresolved and a best plan is recorded;
  * a free-angle lower bound (results/improve/dvc3/global_bound.json) is used only if it holds a numeric
    independently recomputed bound;
  * if a source file is missing or unreadable, the value from the previous round is used (DEFAULTS below).
Missing per-plan values that have no source are written as \\TODO{...} (red in the PDF) and listed on stderr.
Run:  python3 report/make_numbers.py
"""
import csv, json, glob, sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
IM = R / "improve"
OUT = Path(__file__).resolve().parent
WORD = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}
warn = []


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def fnum(x, nd=3):
    return f"{x:.{nd}f}"


def pct_signed(new, base):
    v = (new / base - 1) * 100
    s = f"{abs(v):.1f}"
    return ("$+$" if v > 0 else "$-$") + s + r"\%", abs(v)


M = {}  # macro name -> value (string)
J = {}  # numbers.json


def mac(name, val):
    M[name] = str(val)


# ------------------------------------------------------------------ easy plan and fixed numbers
easy_obj = 52.5344163387
res = jload(R / "results.json")
fc = {}
try:
    for r in csv.DictReader(open(R / "final_comparison.csv")):
        fc[tuple(sorted(int(a) for a in r["beams"].split()))] = r
    easy_obj = float(fc[(0, 72, 144, 216, 288)]["objective"])
except Exception:
    warn.append("final_comparison.csv unreadable; easy objective default")
EASY_ANG = (0, 72, 144, 216, 288)
mac("ObjEasy", fnum(easy_obj))
mac("AngEasy", "0, 72, 144, 216, 288")
mac("ObjEasyNoCap", "51.824"); mac("PctCap", "1.37"); mac("MaxDoseNoCap", "124.6"); mac("DualGapNoCap", r"9\times10^{-13}")
mac("DualGapCap", r"1\times10^{-11}"); mac("BodyRowsUsed", "5,785"); mac("BodyRowsTotal", "675,120")
all20 = 32.67161012710508
sweep = jload(R / "bao_sweep.json")
try:
    all20 = sweep["all_beams_lp"]["objective"]
except Exception:
    warn.append("bao_sweep.json unreadable")
mac("ObjAllTwenty", fnum(all20, 2))
all10 = (res or {}).get("all10_lp", {}).get("objective", 40.4825)
mac("ObjAllTen", fnum(all10, 3))
mac("PctFiveVsAllTen", f"{(47.204994281267524 / all10 - 1) * 100:.1f}")
mb = {}
for k in (3, 4, 5):
    try:
        mb[k] = sweep[str(k)]["milp"]["best_bound"]
    except Exception:
        mb[k] = {3: 32.033, 4: 31.346, 5: 31.853}[k]
    mac("MilpBound" + WORD[k], fnum(mb[k], 2))
mac("MilpNodes", "0, 0 and 87")

# ------------------------------------------------------------------ certified 36-degree grid
cert36 = {}
for k in (3, 4, 5, 6):
    try:
        e = res["enumeration"]["per_K"][str(k)]
        cert36[k] = (e["opt"], e["angles"], e["n"])
    except Exception:
        cert36[k] = {3: (63.1642, [72, 180, 288], 120), 4: (55.2976, [108, 144, 180, 252], 210),
                     5: (47.2050, [108, 144, 180, 216, 252], 252), 6: (44.0657, [72, 108, 144, 180, 216, 252], 210)}[k]
        warn.append(f"results.json enumeration K={k} default used")

# ------------------------------------------------------------------ 18-degree grid
cert18 = {3: (60.78907, [90, 180, 270], True), 4: (49.262593, [54, 126, 180, 270], True)}
k4 = jload(IM / "cert18" / "K4_summary.json")
if k4 and k4.get("best"):
    cert18[4] = (k4["best"], cert18[4][1], True)
grid18_best = {5: (44.203238, [90, 126, 180, 198, 234]), 6: (42.027, None)}
ft = jload(IM / "bao18" / "final_table.json")
if ft:
    for k in (5, 6):
        if str(k) in ft:
            grid18_best[k] = (ft[str(k)]["objective"], ft[str(k)]["angles"])
cert18b_used = []
for k in (5, 6):
    s = jload(IM / "cert18b" / f"K{k}_summary.json")
    if not s:
        continue
    c = s.get("counts", {})
    total = sum(v for kk, v in c.items() if kk != "unresolved")
    if c.get("unresolved", 0) == 0 and total == comb(20, k) and s.get("best"):
        ang = None
        try:
            import numpy as np
            ang = sorted(int(a) for a in np.load(IM / "cert18b" / f"best_K{k}.npz")["angles"])
        except Exception:
            pass
        cert18[k] = (float(s["best"]), ang, True)
        cert18b_used.append(k)
    else:
        warn.append(f"cert18b K{k}: summary present but counts do not prove a certificate; ignored")

s5 = jload(IM / "cert18b" / "K5_summary.json") or {}
if 5 in cert18b_used:
    mac("CertFiveSets", f"{sum(1 for _ in open(IM / 'cert18b' / 'K5.jsonl')):,}")
    mac("CertFiveMin", f"{int(s5['smallest_bound'] * 1e4) / 1e4:.4f}"); mac("CertFiveRe", s5["rechecked"])

# ------------------------------------------------------------------ best-found 2-degree plans
best = {}
src = {}
fine2 = jload(IM / "fine2" / "final_6_5_4_3.json") or {}
default_best = {3: (60.1806085, [86, 186, 272]), 4: (47.7167800, [62, 122, 174, 270]),
                5: (41.6321679, [90, 126, 172, 190, 240]), 6: (37.7359284, [84, 130, 172, 192, 238, 288])}
for k in (3, 4, 5, 6):
    e = fine2.get(str(k))
    if e and e.get("verified"):
        best[k] = dict(obj=float(e["objective"]), ang=sorted(e["angles"]), entry=e)
    else:
        best[k] = dict(obj=default_best[k][0], ang=default_best[k][1], entry=None)
        warn.append(f"fine2 K={k} not readable/verified; default")
    src[k] = f"results/improve/fine2/best_K{k}.npz"
glob_fin = jload(IM / "global" / "final.json") or {}
changed = {}
for k in (3, 4, 5, 6):
    e = glob_fin.get(str(k))
    if e and e.get("verified") and float(e["objective"]) < best[k]["obj"] - 1e-9:
        best[k] = dict(obj=float(e["objective"]), ang=sorted(e["angles"]), entry=e)
        src[k] = f"results/improve/global/best_K{k}.npz"
        changed[k] = True
    elif e:
        warn.append(f"global K={k}: not accepted (verified={e.get('verified')}, obj={e.get('objective')})")
for k in (3, 4, 5, 6):
    mac("Changed" + WORD[k], "true" if changed.get(k) else "false")

# ------------------------------------------------------------------ rotations of the equispaced 5-beam plan
O = {}
files = glob.glob(str(IM / "*" / "evals.jsonl")) + glob.glob(str(IM / "*" / "search_cache.jsonl")) + glob.glob(str(R / "enum" / "K*.jsonl"))
for f in files:
    for l in open(f):
        try:
            d = json.loads(l)
        except Exception:
            continue
        o = d.get("objective", d.get("exact"))
        if o is None or d.get("pruned") or d.get("converged", True) is False:
            continue
        a = tuple(sorted(int(x) % 360 for x in d["angles"]))
        O[a] = min(O.get(a, 1e9), float(o))
rot = {}
for off in range(0, 72, 2):
    a = tuple(sorted((off + 72 * i) % 360 for i in range(5)))
    if a in O:
        rot[off] = (O[a], a)
bj = jload(IM / "global" / "baselines.json")
if bj and "5" in bj:
    for off, r in bj["5"].get("all", {}).items():
        rot[int(off)] = (float(r["objective"]), tuple(r["angles"]))
rb = min(rot.items(), key=lambda kv: kv[1][0])
mac("RotCount", len(rot)); mac("OffRotBest", rb[0]); mac("ObjRotBest", fnum(rb[1][0]))
mac("AngRotBest", ", ".join(map(str, rb[1][1])))
mac("PctEasyVsRot", pct_signed(rb[1][0], easy_obj)[0])
rw = max(rot.values(), key=lambda v: v[0])
mac("ObjRotWorst", fnum(rw[0]))
mac("PctCertVsRot", pct_signed(cert36[5][0], rb[1][0])[0])
mac("PctBestFiveVsRot", pct_signed(best[5]["obj"], rb[1][0])[0])
mac("RedBestFiveVsRot", f"{abs(best[5]['obj'] / rb[1][0] - 1) * 100:.1f}")
mac("PctSixVsRot", pct_signed(best[6]["obj"], rb[1][0])[0])
mac("RotVerified", "true" if (bj and "5" in bj) else "false")

# ------------------------------------------------------------------ per-K macros and cells
for k in (3, 4, 5, 6):
    W = WORD[k]
    o36, a36, _ = cert36[k]
    mac(f"Obj{W}CertA", fnum(o36)); mac(f"Ang{W}CertA", ", ".join(map(str, a36)))
    mac(f"Obj{W}Best", fnum(best[k]["obj"])); mac(f"Ang{W}Best", ", ".join(map(str, best[k]["ang"])))
    sp, red = pct_signed(best[k]["obj"], easy_obj)
    mac(f"Pct{W}Best", sp); mac(f"Red{W}Best", f"{red:.1f}")
    sp, red = pct_signed(o36, easy_obj)
    mac(f"Pct{W}CertA", sp); mac(f"Red{W}CertA", f"{red:.1f}")
    if k in cert18:
        o, a, _ = cert18[k]
        angs = f" ({', '.join(map(str, a))})" if a else ""
        sp, red = pct_signed(o, easy_obj); mac(f"Pct{W}CertB", sp); mac(f"Red{W}CertB", f"{red:.1f}")
        mac(f"Obj{W}CertB", fnum(o)); mac(f"Cert{W}B", "true")
        mac(f"Cell{W}B", r"\textbf{" + fnum(o) + "}" + angs)
    else:
        mac(f"Cert{W}B", "false")
        g = grid18_best.get(k)
        mac(f"Cell{W}B", "not proven" + (f" (best {fnum(g[0])})" if g else ""))
        if g:
            mac(f"Obj{W}GridB", fnum(g[0]))
    mac(f"Cell{W}A", fnum(o36) + (f" ({', '.join(map(str, a36))})" if k in (5, 6) else ""))
    mac(f"Cell{W}Best", fnum(best[k]["obj"]) + f" ({', '.join(map(str, best[k]['ang']))})")
mac("RedFiveCertVsAllTen", "16.6")

mac("FirstAngSix", min(best[6]["ang"])); mac("LastAngSix", max(best[6]["ang"]))
# ------------------------------------------------------------------ seven beams and like-for-like baselines
e7 = glob_fin.get("7")
if e7 and e7.get("verified"):
    best[7] = dict(obj=float(e7["objective"]), ang=sorted(e7["angles"]), entry=e7)
    mac("ObjSevenBest", fnum(e7["objective"])); mac("AngSevenBest", ", ".join(map(str, sorted(e7["angles"]))))
    mac("PctSevenBest", pct_signed(e7["objective"], easy_obj)[0])
    mac("CellSevenBest", fnum(e7["objective"]) + f" ({', '.join(map(str, sorted(e7['angles'])))})")
EQ = {}
for k in (5, 6, 7):
    if bj and str(k) in bj and k in best:
        z0, zb = bj[str(k)]["offset0"]["objective"], bj[str(k)]["best_rotated"]["objective"]
        EQ[k] = (z0, zb)
        mac(f"Eq{WORD[k]}Zero", fnum(z0)); mac(f"Eq{WORD[k]}Rot", fnum(zb))
        mac(f"Eq{WORD[k]}Off", bj[str(k)]["best_rotated"]["offset"])
        mac(f"Gain{WORD[k]}Zero", f"{(1 - best[k]['obj'] / z0) * 100:.1f}")
        mac(f"Gain{WORD[k]}Rot", f"{(1 - best[k]['obj'] / zb) * 100:.1f}")

# ------------------------------------------------------------------ free-angle lower bound
gbj = jload(IM / "dvc3" / "global_bound.json")
glb = None
if gbj and isinstance(gbj.get("bound_independent"), (int, float)):
    glb = float(gbj["bound_independent"])
mac("GlobalBound", "true" if glb else "false")
if glb:
    mac("GlobalLB", f"{int(glb * 1000) / 1000:.3f}")  # rounded down: it is a lower bound
    mac("GlobalConv", "true" if gbj.get("converged_exact") else "false")
    mac("GapFiveToLB", f"{(best[5]['obj'] / glb - 1) * 100:.0f}")
    mac("GapSixToLB", f"{(best[6]['obj'] / glb - 1) * 100:.0f}")

# ------------------------------------------------------------------ rectal limit (fixed plans from rounds 1-2)
floor = 0.012172854534388313
fn = jload(IM / "dvc" / "floor_new.json")
if fn and fn.get("V_floor"):
    floor = fn["V_floor"]
mac("VFloor", f"{floor * 100:.2f}")
mac("DvcEquiLimit", "15.76"); mac("DvcEquiObj", "54.375"); mac("DvcEquiPrice", "3.5"); mac("DvcEquiFree", "18.7")
mac("DvcEquiSeventeenObj", "52.683"); mac("DvcEquiSeventeenPrice", "0.28")
dv2 = jload(IM / "dvc2" / "verified_table.json")
dvA = dvB = None
try:
    dvA = [x for x in dv2["A"] if x["alpha"] == 0.1275][0]
    dvB = [x for x in dv2["B"] if x["alpha"] == 0.1275][0]
except Exception:
    warn.append("dvc2 verified_table unreadable; defaults")
mac("DvcCertObj", fnum(dvA["objective"]) if dvA else "48.864")
mac("DvcCertPrice", f"{dvA['price']:.2f}" if dvA else "3.52")
mac("DvcCertRealised", f"{dvA['V50'] * 100:.2f}" if dvA else "12.72")
mac("DvcCertVox", dvA["n"] if dvA else 209)
mac("DvcBestObj", fnum(dvB["objective"]) if dvB else "42.612")
mac("DvcBestPrice", f"{dvB['price']:.2f}" if dvB else "2.35")
mac("DvcCertFree", "14.18"); mac("DvcBestFree", "13.76")
mac("AngDvcBest", "90, 126, 172, 190, 240")

d3 = (jload(IM / "dvc3" / "alpha_table_B.json") or {}).get("rows", [])
d3 = {round(q["alpha"] * 1e4): q for q in d3 if q.get("verified_ok") and q.get("objective") is not None}
dvc_rows = []
for a in sorted(d3, reverse=True):
    q = d3[a]
    lim = r"tightest reached" if a < 1225 else f"{a / 100:g}" + r"\%"
    dvc_rows.append(f"{lim} & {100 * q['V50']:.2f}\\% ({q['n_over']}) & {q['objective']:.3f} & +{q['price_pct']:.2f}\\% & {100 * q['bladder_V30']:.1f}\\% \\\\")
(OUT / "dvc_rows.tex").write_text("\n".join(dvc_rows) + "\n")
if 1275 in d3:
    mac("DvcBestObj", fnum(d3[1275]["objective"])); mac("DvcBestPrice", f"{d3[1275]['price_pct']:.1f}")
tight = d3[min(d3)]
mac("DvcTightVfifty", f"{100 * tight['V50']:.2f}"); mac("DvcTightObj", fnum(tight["objective"])); mac("DvcTightPrice", f"{tight['price_pct']:.1f}")
fl = jload(IM / "dvc3" / "floor_B.json")
mac("VFloorBest", f"{100 * fl['V50_floor']:.2f}"); mac("VFloorBestVox", fl["count_floor"])

# ------------------------------------------------------------------ per-plan dose metrics and key variables
kv = {}
for kf in (R / "key_variables.csv", IM / "global" / "key_variables.csv", IM / "cert18b" / "key_variables.csv"):
    try:
        for r in csv.DictReader(open(kf)):
            kv.setdefault(r["plan"], []).append(r)
    except Exception:
        warn.append(f"{kf} not found")
PL = [("Easy", "Easy LP, 5 equispaced beams", "results/easy_solution.npz", EASY_ANG),
      ("CertFive", "Proven best 5 (36$^\\circ$ grid)", "results/enum/best_K5.npz", tuple(cert36[5][1])),
      ("CertFiveB", "Proven best 5 (18$^\\circ$ grid)", "results/improve/cert18b/best_K5.npz", tuple(cert18[5][1])),
      ("BestFive", "Best found 5 (2$^\\circ$ angles)", src[5], tuple(best[5]["ang"])),
      ("BestSix", "Best found 6 (2$^\\circ$ angles)", src[6], tuple(best[6]["ang"]))]


def todo(what):
    warn.append("TODO cell: " + what)
    return r"\TODO{" + what + "}"


for tag, label, path, ang in PL:
    rows = kv.get(path)
    base = fc.get(ang)
    ent = None
    if tag == "BestFive":
        ent = best[5]["entry"]
    if tag == "BestSix":
        ent = best[6]["entry"]
    obj = {"Easy": easy_obj, "CertFive": cert36[5][0], "CertFiveB": cert18[5][0], "BestFive": best[5]["obj"], "BestSix": best[6]["obj"]}[tag]
    mac(f"Obj{tag}", fnum(obj))
    mac(f"Ang{tag}", ", ".join(map(str, ang)))
    mac(f"Pct{tag}", pct_signed(obj, easy_obj)[0])

    def pick(csvkey_fc, jsonget, fmt, what, scale=1.0):
        if base is not None and csvkey_fc in base:
            return fmt % (float(base[csvkey_fc]) * scale)
        if ent is not None:
            try:
                return fmt % (jsonget(ent) * scale)
            except Exception:
                pass
        return todo(what)
    mac(f"RectMean{tag}", pick("rectum_mean", lambda e: e["dose_stats"]["Rectum"]["mean"], "%.1f", f"rect mean {tag}"))
    mac(f"BladMean{tag}", pick("bladder_mean", lambda e: e["dose_stats"]["Bladder"]["mean"], "%.1f", f"bladder mean {tag}"))
    mac(f"BodyMean{tag}", pick("body_mean", lambda e: e["dose_stats"]["BODY"]["mean"], "%.2f", f"body mean {tag}"))
    mac(f"BodyMax{tag}", "74.8")
    mac(f"Dninetyfive{tag}", pick("ptv68_D95", lambda e: e["dose_stats"]["PTV_68"]["D95"], "%.2f", f"D95 {tag}"))
    if rows:
        r0 = rows[0]
        mac(f"RectVfifty{tag}", "%.1f" % (float(r0["rect_V50"]) * 100))
        mac(f"BladVthirty{tag}", "%.1f" % (float(r0["bladder_V30"]) * 100))
        mac(f"ActiveBeamlets{tag}", r0["plan_active_beamlets"]); mac(f"TotalBeamlets{tag}", r0["plan_beamlets"])
        mac(f"MaxInt{tag}", f"{float(r0['plan_max_intensity']):,.0f}".replace(",", r"\,"))
        mac(f"TotInt{tag}", f"{float(r0['plan_total_intensity']) / 1e3:,.0f}".replace(",", r"\,"))
        mac(f"AtBound{tag}", r0["plan_at_upper_bound"])
    else:
        mac(f"RectVfifty{tag}", pick("rectum_V50", lambda e: e["rectum_V50"], "%.1f", f"rect V50 {tag}", 100))
        mac(f"BladVthirty{tag}", pick("bladder_V30", lambda e: None, "%.1f", f"bladder V30 {tag}", 100))
        for nm in ("ActiveBeamlets", "TotalBeamlets", "MaxInt", "TotInt", "AtBound"):
            mac(f"{nm}{tag}", todo(f"key variable {nm} {tag} ({path} not in key_variables.csv)"))
    J[tag] = dict(label=label, angles=list(ang), objective=obj, path=path,
                  rect_mean=M[f"RectMean{tag}"], bladder_V30=M[f"BladVthirty{tag}"], rect_V50=M[f"RectVfifty{tag}"],
                  bladder_mean=M[f"BladMean{tag}"])

# whole-organ figures (including the voxels inside the targets), scripts/15_weights_and_organs.py
for r in csv.DictReader(open(R / "whole_organ_metrics.csv")):
    if r["plan"].startswith("BestSixLimit"):
        continue
    mac("WRect" + r["plan"], f"{100 * float(r['Rectum_V50_whole']):.1f}")
    mac("WBlad" + r["plan"], f"{100 * float(r['Bladder_V30_whole']):.1f}")
    mac("OBlad" + r["plan"], f"{100 * float(r['Bladder_V30_outside']):.1f}")

# whole-bladder goal on the best 6 beams (scripts/16, 17) and other objective weights (scripts/15)
RB = IM / "robust"
bg = jload(RB / "bladder_goal_K6.json"); bf = jload(RB / "bladder_floor_K6.json")
mac("BgForced", f"{bf['forced']:,}"); mac("BgFloorHot", f"{bf['floor_hot']:,}"); mac("BgFloor", f"{int(1000 * bf['floor_V30_whole']) / 10:.1f}")
mac("BgAllowed", f"{bf['allowed_by_goal']:,}"); mac("BgFree", f"{100 * bg['free_V30_whole']:.1f}")
bg_rows = [f"no limit & {100 * bg['free_V30_whole']:.1f}\\% & {100 * bg['free_hot'] / 9708:.1f}\\% & {bg['free_objective']:.3f} & --- \\\\"]
reached = [(float(k), v) for k, v in sorted(bg["limits"].items(), reverse=True) if v["reached"]]
for k, v in reached:
    bg_rows.append(f"{100 * k:g}\\% & {100 * v['V30_whole']:.1f}\\% & {100 * v['V30_outside']:.1f}\\% & {v['objective']:.3f} & +{v['price_pct']:.1f}\\% \\\\")
(OUT / "bladder_rows.tex").write_text("\n".join(bg_rows) + "\n")
mac("BgFirstLimit", f"{100 * reached[0][0]:g}"); mac("BgFirstPrice", f"{reached[0][1]['price_pct']:.1f}")
mac("BgTight", f"{100 * reached[-1][1]['V30_whole']:.1f}"); mac("BgTightPrice", f"{reached[-1][1]['price_pct']:.1f}")
failed = [float(k) for k, v in bg["limits"].items() if not v["reached"]]
mac("BgFailed", f"{100 * max(failed):g}" if failed else todo("no failed limit recorded"))
W8 = jload(RB / "weights.json"); wrows = []; gains = []
for c, lab in (("base", "1, 0.6, 0.6 (used)"), ("rectum2", "2, 0.6, 0.6"), ("bladder2", "1, 1.2, 0.6"), ("body2", "1, 0.6, 1.2"), ("equal", "1, 1, 1")):
    q = W8[c]; o = {k: q[k]["objective"] for k in ("easy", "rotation", "cert18", "best5", "best6")}; g = q["grid36"]
    assert g["unresolved"] == 0
    pc = lambda v: f"$-${100 * (1 - v / o['easy']):.1f}\\%"
    gains.append((1 - o["best5"] / o["easy"], 1 - o["best5"] / o["rotation"]))
    wrows.append(f"{lab} & {o['easy']:.2f} & {o['rotation']:.2f} & {o['cert18']:.2f} & {o['best5']:.2f} ({pc(o['best5'])}) & {o['best6']:.2f} ({pc(o['best6'])}) & {', '.join(map(str, g['best']['angles']))} \\\\")
(OUT / "weight_rows.tex").write_text("\n".join(wrows) + "\n")
for n, k in (("Easy", 0), ("Rot", 1)):
    mac("WGainMin" + n, f"{100 * min(x[k] for x in gains):.1f}"); mac("WGainMax" + n, f"{100 * max(x[k] for x in gains):.1f}")
mac("WSameGrid", sum(W8[c]["grid36"]["best"]["angles"] == list(cert36[5][1]) for c in ("rectum2", "bladder2", "body2", "equal")))
J["weights"] = {c: {k: W8[c][k]["objective"] for k in ("easy", "rotation", "cert18", "best5", "best6")} for c in ("base", "rectum2", "bladder2", "body2", "equal")}

# per-beam table: one block per plan, one column per beam
lines = []
for tag, label, path, ang in PL:
    rows = kv.get(path)
    if not rows:
        lines.append(label + " & " + todo(f"per-beam rows for {path}") + r" \\")
        continue
    by = sorted(rows, key=lambda r: int(r["beam_angle"]))
    pad = [""] * (6 - len(by))
    cells = lambda f: " & ".join([f(r) for r in by] + pad) + r" \\"
    lines.append(r"\textbf{" + label + "} & " + cells(lambda r: r"\textbf{" + r["beam_angle"] + r"$^\circ$}"))
    lines.append(r"\quad total intensity ($\times10^3$) & " + cells(lambda r: f"{float(r['beam_total_intensity']) / 1e3:.0f}"))
    lines.append(r"\quad active\,/\,all beamlets & " + cells(lambda r: f"{r['beam_active_beamlets']}\\,/\\,{r['beam_beamlets']}") + r"[3pt]")
(OUT / "keyvars_rows.tex").write_text("\\begin{tabular}{@{}l*{6}{c}@{}}\n\\toprule\nPlan & \\multicolumn{6}{c}{Beams}\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ writing
J["K"] = {str(k): dict(cert36=cert36[k][0], best=best[k]["obj"], best_angles=best[k]["ang"],
                       cert18=cert18[k][0] if k in cert18 else None,
                       grid18_best=(grid18_best[k][0] if (k in grid18_best and k not in cert18) else None))
          for k in (3, 4, 5, 6)}
if 7 in best:
    J["K"]["7"] = dict(cert36=None, best=best[7]["obj"], best_angles=best[7]["ang"], cert18=None, grid18_best=None)
J["equi"] = {str(k): dict(offset0=v[0], best=v[1]) for k, v in EQ.items()}
J["easy"] = easy_obj; J["rot_best"] = rb[1][0]; J["global_lb"] = glb
J["cert18b_used"] = cert18b_used
J["changed"] = {str(k): True for k in changed}

out = ["% AUTO-GENERATED by report/make_numbers.py -- do not edit; rerun the script.",
       "\\newif\\ifGlobalBound \\Global" + ("Boundtrue" if glb else "Boundfalse")]
for k in (3, 4, 5, 6):
    W = WORD[k]
    out.append(f"\\newif\\ifCert{W}B \\Cert{W}B" + ("true" if k in cert18 else "false"))
    out.append(f"\\newif\\ifChanged{W} \\Changed{W}" + ("true" if changed.get(k) else "false"))
out.append("\\newif\\ifRotVerified \\RotVerified" + ("true" if M["RotVerified"] == "true" else "false"))
out.append("\\newif\\ifGlobalConv \\GlobalConv" + ("true" if glb and gbj.get("converged_exact") else "false"))
skip = {"GlobalBound", "GlobalConv", "RotVerified"} | {f"{p}{WORD[k]}{s}" for k in WORD for p in ("Changed",) for s in ("",)} \
    | {f"Cert{WORD[k]}B" for k in WORD}
for n, v in M.items():
    if n in skip:
        continue
    out.append(f"\\newcommand{{\\{n}}}{{{v}}}")
(OUT / "numbers.tex").write_text("\n".join(out) + "\n")
(OUT / "numbers.json").write_text(json.dumps(J, indent=1, default=str))
for w in warn:
    print("WARN:", w, file=sys.stderr)
print(f"wrote numbers.tex ({len(M)} macros), numbers.json, keyvars_rows.tex; changed K: {sorted(changed)}; "
      f"cert18b: {cert18b_used}; global LB: {glb}")
