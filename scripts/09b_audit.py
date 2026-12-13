"""Independent audit of results/improve/cert18b/K{K}.jsonl. Reads only the records (no src imports, no LP).
Usage: 09b_audit.py K [tag]. Every K-subset of the 20 grid angles must be (a) solved with a verified objective, or (b) contained in a
record with outcome 'pruned' and lb > optimum, or (c) contained in an 'infeasible' record. Writes audit_K{K}.json."""
import itertools, json, sys
from pathlib import Path
K = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else ""
D = Path(__file__).resolve().parents[1] / "results" / "improve" / "cert18b"
GRID = list(range(0, 360, 18))
recs = [json.loads(l) for l in (D / f"K{K}{tag}.jsonl").read_text().splitlines() if l.strip()]
problems = []
solved = {}                                    # K-subset -> best verified objective
for r in recs:
    a = tuple(sorted(r["angles"]))
    if not set(a) <= set(GRID) or len(set(a)) != len(a): problems.append(("bad angles", a))
    if r["outcome"] == "solved" and len(a) == K:
        if not r.get("verified"): problems.append(("solved but not verified", a)); continue
        solved[a] = min(solved.get(a, 1e99), r["objective"])
opt = min(solved.values()) if solved else None
opt_set = min(solved, key=solved.get) if solved else None
cov = {}                                       # K-subset -> ("solved"/"pruned"/"infeasible", bound)
smallest = 1e99; n_pruned_rec = n_inf_rec = 0; by_m = {}
for r in recs:
    a = tuple(sorted(r["angles"]))
    if r["outcome"] == "pruned":
        if opt is None or not r["lb"] > opt: problems.append(("pruned bound not above optimum", a, r["lb"])); continue
        smallest = min(smallest, r["lb"]); n_pruned_rec += 1; by_m[len(a)] = by_m.get(len(a), 0) + 1
        for s in itertools.combinations(a, K): cov.setdefault(s, ("pruned", r["lb"]))
    elif r["outcome"] == "infeasible":
        n_inf_rec += 1
        for s in itertools.combinations(a, K): cov.setdefault(s, ("infeasible", None))
for s, v in solved.items():
    if opt is not None and v < opt - 1e-12: problems.append(("solved below optimum?", s))
    cov[s] = ("solved", v)
allK = list(itertools.combinations(GRID, K))
unc = [s for s in allK if s not in cov]
cnt = {k: sum(1 for v in cov.values() if v[0] == k) for k in ("solved", "pruned", "infeasible")}
unres = sum(1 for r in recs if r["outcome"] == "unresolved" and len(r["angles"]) == K)
lbs_K = sorted(v[1] for v in cov.values() if v[0] == "pruned")
cert = (len(unc) == 0 and not problems and opt is not None)
out = dict(K=K, n_records=len(recs), total_subsets=len(allK), covered=len(allK) - len(unc), uncovered=len(unc),
           covered_by_solved=cnt["solved"], covered_by_pruned=cnt["pruned"], covered_by_infeasible=cnt["infeasible"],
           pruned_records=n_pruned_rec, pruned_records_by_size=by_m, infeasible_records=n_inf_rec,
           optimum=opt, optimum_angles=list(opt_set) if opt_set else None, smallest_pruning_bound=None if smallest > 1e98 else smallest,
           margin_over_optimum=None if smallest > 1e98 or opt is None else smallest - opt,
           solved_subsets=len(solved), unresolved_Ksubset_records=unres, problems=problems[:20], n_problems=len(problems),
           certified=cert, uncovered_examples=unc[:10])
(D / f"audit_K{K}{tag}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
