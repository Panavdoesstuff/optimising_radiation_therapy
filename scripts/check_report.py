"""Check every headline number in the final report against the saved results (no data needed).

Each claim is the number as printed in the report (report/main.tex -> report/main.pdf) and the file it
comes from. A claim passes when the saved value, rounded to the printed precision, equals the printed
number, and the number appears in report/main.tex. A claim passes when the saved value, rounded to the precision printed in the report,
equals the printed number. Run in CI so the report, results/SUMMARY.md and results/ cannot drift apart.

    python scripts/check_report.py        exit code 1 if any claim fails
"""
import csv, json, sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def js(p):
    return json.loads((R / p).read_text())


def jl(p):
    return [json.loads(l) for l in (R / p).read_text().splitlines() if l.strip()]


def table(p, key="plan"):
    return {row[key]: row for row in csv.DictReader((R / p).open())}


res, easy = js("results.json"), js("results.json")["easy"]
sweep = js("bao_sweep.json")
fc = table("final_comparison.csv")
vs = table("verification_summary.csv")
cap = table("before_after_body_cap.csv")
sanity = list(csv.DictReader((R / "sanity_checks.csv").open()))
enum = {K: jl(f"enum/K{K}.jsonl") for K in (3, 4, 5, 6)}
fine2 = js("improve/fine2/final_6_5_4_3.json")
dvc2 = js("improve/dvc2/verified_table.json")
floor = js("dvc_floor.json")                 # round 1: 14 voxels forced
floor2 = js("improve/dvc/floor_new.json")     # round 2: +6, 20 in total
b18 = jl("improve/bao18/K3.jsonl")
c18 = jl("improve/cert18/K4.jsonl")
EASY = float(fc["Easy LP: 5 equispaced beams"]["objective"])
opt = lambda K: min(r["objective"] for r in enum[K] if r["outcome"] == "solved")
pct = lambda a, b: 100 * (a / b - 1)

CLAIMS = [  # (section, what, printed in report, saved value)
    ("1", "PTV68 voxels", "6770", easy["set_sizes"]["PTV_68"]),
    ("1", "PTV56 voxels", "8483", easy["set_sizes"]["PTV_56"]),
    ("1", "rectum voxels", "1643", easy["set_sizes"]["Rectum"]),
    ("1", "bladder voxels", "9708", easy["set_sizes"]["Bladder"]),
    ("1", "body voxels", "675120", easy["set_sizes"]["BODY"]),
    ("2", "check A: values compared", "12", sum(r["check"] == "A_ones" for r in sanity)),
    ("2", "check A: max rel. error (x1e-5)", "2.9", 1e5 * max(float(r["rel_err"]) for r in sanity if r["check"] == "A_ones")),
    ("2", "check B: values compared", "7", sum(r["check"] == "B_lp" for r in sanity)),
    ("2", "check B: max rel. error (x1e-4)", "4.3", 1e4 * max(float(r["rel_err"]) for r in sanity if r["check"] == "B_lp")),
    ("3", "easy LP objective", "52.534", EASY),
    ("3", "easy LP without body cap", "51.824", float(cap["Easy LP (5 equispaced beams)"]["objective_no_cap"])),
    ("3", "price of the body cap (%)", "1.37", pct(EASY, float(cap["Easy LP (5 equispaced beams)"]["objective_no_cap"]))),
    ("3", "max normal-tissue dose without cap (Gy)", "124.6", float(cap["Easy LP (5 equispaced beams)"]["max_body_no_cap"])),
    ("3", "beamlets on 5 beams", "721", easy["model"]["n_vars"]),
    ("3", "body rows generated", "5785", easy["model"]["body_rows"]),
    ("3", "rectum mean, capped (Gy)", "28.23", easy["verification"]["objective_terms_mean_dose"]["Rectum"]),
    ("3", "bladder mean, capped (Gy)", "31.29", easy["verification"]["objective_terms_mean_dose"]["Bladder"]),
    ("3", "body mean, capped (Gy)", "9.22", easy["verification"]["objective_terms_mean_dose"]["BODY"]),
    ("3", "PTV68 D95 (Gy)", "68.61", easy["verification"]["dose_stats"]["PTV_68"]["D95"]),
    ("3", "PTV56 D95 (Gy)", "57.17", easy["verification"]["dose_stats"]["PTV_56"]["D95"]),
    ("4.2", "all-20-beam LP", "32.67", sweep["all_beams_lp"]["objective"]),
    ("4.2", "relaxation budget sum y_b", "5.34", res["all10_lp"]["y20_relaxation_sum"]),
    ("4.2", "MILP smallest gap (%)", "28", 100 * min(sweep[k]["gap"] for k in "345")),
    ("4.2", "MILP largest gap (%)", "46", 100 * max(sweep[k]["gap"] for k in "345")),
    ("4.2", "MILP nodes K=5", "87", sweep["5"]["milp"]["nodes"]),
    ("4.3", "36-degree subsets", "792", sum(len(v) for v in enum.values())),
    ("4.3", "infeasible 3-beam subsets", "6", sum(r["outcome"] == "infeasible" for r in enum[3])),
    ("4.3", "18-degree K=3 pruned", "1042", Counter(r["outcome"] for r in b18)["pruned"]),
    ("4.3", "18-degree K=3 infeasible", "98", Counter(r["outcome"] for r in b18)["infeasible"]),
    ("4.3", "18-degree K=4 pruned", "4844", Counter(r["outcome"] for r in c18)["pruned"]),
    ("4.3", "18-degree K=4 optimum", "49.263", js("improve/cert18/K4_summary.json")["best"]),
    ("4.5", "certified K=3, 36 deg", "63.164", opt(3)),
    ("4.5", "certified K=4, 36 deg", "55.298", opt(4)),
    ("4.5", "certified K=5, 36 deg", "47.205", opt(5)),
    ("4.5", "certified K=6, 36 deg", "44.066", opt(6)),
    ("4.5", "certified K=3, 18 deg", "60.789", js("improve/bao18/K3_final.json")["objective"]),
    ("4.5", "best found K=3", "60.181", fine2["3"]["objective"]),
    ("4.5", "best found K=4", "47.717", fine2["4"]["objective"]),
    ("4.5", "best found K=5", "41.632", fine2["5"]["objective"]),
    ("4.5", "best found K=6", "37.736", fine2["6"]["objective"]),
    ("4.5", "certified best 5 vs easy (%)", "-10.1", pct(opt(5), EASY)),
    ("4.5", "best found 5 vs easy (%)", "-20.8", pct(fine2["5"]["objective"], EASY)),
    ("4.5", "best found 6 vs easy (%)", "-28.2", pct(fine2["6"]["objective"], EASY)),
    ("4.5", "best found 3 vs easy (%)", "14.6", pct(fine2["3"]["objective"], EASY)),
    ("4.5", "bladder mean, best found 5 (Gy)", "23.6", float(fc["Best found 5 (2° angles)"]["bladder_mean"])),
    ("4.5", "rectum V50, easy (%)", "18.7", 100 * float(fc["Easy LP: 5 equispaced beams"]["rectum_V50"])),
    ("4.6", "forced rectal voxels", "20", floor2["n_forced_total"]),
    ("4.6", "proven V50 floor (%)", "1.22", 100 * floor2["n_forced_total"] / floor["n_voxels"]),
    ("4.6", "certified best 5 at 12.75% limit", "48.864", dvc2["A"][-1]["objective"]),
    ("4.6", "  price (%)", "3.52", dvc2["A"][-1]["price"]),
    ("4.6", "best found 5 at 12.75% limit", "42.612", dvc2["B"][-1]["objective"]),
    ("4.6", "  price (%)", "2.35", dvc2["B"][-1]["price"]),
    ("4.6", "equispaced at 17% limit", "52.683", float(vs["Rectum DVC plan (easy beams)"]["objective"])),
    ("5", "beam budget K=5 vs all 10 candidates (%)", "16.6", pct(opt(5), res["all10_lp"]["objective"])),
    # largest relative violation over every plan whose objective the report quotes (Tables 2-6).
    # The 30 Nov PDF printed 3.2e-10 (the largest among the 2-degree plans only); the certified K=6
    # plan in Table 4 reaches 1.2e-9. Corrected in report/main.tex (docs/REPORT_CORRECTIONS.md).
    ("abstract", "largest violation of a quoted plan (x1e-9)", "1.2", 1e9 * max(
        [float(r["max_rel_violation"]) for r in vs.values()]
        + [float(r["max_rel_violation"]) for r in fc.values()]
        + [fine2[k]["max_rel_violation"] for k in fine2])),
]


def rounds_to(value, printed):
    q = Decimal(printed.lstrip("-+"))
    places = Decimal(1).scaleb(q.as_tuple().exponent)
    return Decimal(repr(abs(value))).quantize(places, ROUND_HALF_UP) == q and (value < 0) == printed.startswith("-")


TEX = (Path(__file__).resolve().parents[1] / "report" / "main.tex").read_text().replace(",", "").replace("{}", "")

bad = 0
for sec, what, printed, value in CLAIMS:
    ok = rounds_to(float(value), printed) and printed in TEX
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} §{sec:<8} {what:<45} report {printed:>8}   saved {float(value):.6g}")
print(f"\n{len(CLAIMS) - bad}/{len(CLAIMS)} report numbers match the saved results")
sys.exit(1 if bad else 0)
