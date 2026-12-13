"""Cross-check of the superset argument. (1) Solve >=30 random supersets (size 6/7) to LP optimality WITHOUT cutoff and compare the
value with every exact subset value cached in results/improve/bao18/search_cache.jsonl that they contain (needs superset <= subset).
(2) For every pruned/infeasible superset record in a K file, check lb < every cached exact subset value it contains.
Usage: 09b_xcheck.py n seed [K_for_part2]"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import itertools, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, bao_search as bs
D = config.RESULTS_DIR / "improve"
cache = {}
for l in open(D / "bao18" / "search_cache.jsonl"):
    o = json.loads(l)
    if o.get("exact") is not None: cache[tuple(sorted(o["angles"]))] = o["exact"]

def solve_exact(S):
    red, sets, spec = bs._W["red"], bs._W["sets"], bs._W["spec"]
    t0 = time.time()
    r = bs.rowgen_cutoff(red, spec, sets, [red.angles.index(a) for a in S], None, seed_stride=10, max_iter=80)
    return S, (r["objective"] if r.get("converged") else None), r["message"], time.time() - t0

if __name__ == "__main__":
    n, seed = int(sys.argv[1]), int(sys.argv[2]); rng = random.Random(seed)
    keys = sorted(cache); sup = set()
    while len(sup) < n:
        base = rng.choice(keys); m = rng.choice([6, 7])
        extra = rng.sample([a for a in bs.CANDS if a not in base], max(0, m - len(base)))
        S = tuple(sorted(set(base) | set(extra)))
        if len(S) >= 6: sup.add(S)
    sup = sorted(sup)
    with Pool(4, initializer=bs.init_worker, initargs=(bs.load_pool(),)) as p:
        res = p.map(solve_exact, sup, chunksize=1)
    rows = []; bad = 0; ncmp = 0; tight = 1e9
    for S, v, msg, t in res:
        if v is None: rows.append(dict(S=S, value=None, msg=msg)); continue
        subs = [(k, cache[k]) for kk in range(4, len(S)) for k in itertools.combinations(S, kk) if k in cache]
        for k, ev in subs:
            ncmp += 1; tight = min(tight, ev - v)
            if v > ev + 1e-6: bad += 1
        rows.append(dict(S=S, value=v, n_contained_exact=len(subs), min_subset_value=min([e for _, e in subs], default=None),
                         ok=all(v <= e + 1e-6 for _, e in subs)))
    # part 2: recorded prunes vs cached exact values
    part2 = None
    if len(sys.argv) > 3:
        K = int(sys.argv[3]); chk = viol = 0
        for l in open(D / "cert18b" / f"K{K}.jsonl"):
            r = json.loads(l)
            if r["outcome"] == "pruned" and len(r["angles"]) > K:
                S = tuple(sorted(r["angles"]))
                for k in itertools.combinations(S, K):
                    if k in cache:
                        chk += 1
                        if not cache[k] > r["lb"] - 1e-9: viol += 1
        part2 = dict(K=K, pruned_superset_vs_cached_subset_comparisons=chk, violations=viol)
    out = dict(n_supersets=len(sup), n_solved=sum(r["value"] is not None for r in rows), comparisons=ncmp, violations=bad,
               min_gap_subset_minus_superset=tight, part2=part2, rows=rows)
    (D / "cert18b" / "xcheck.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})
