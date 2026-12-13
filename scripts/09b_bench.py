"""Benchmark: random supersets of size m, prune rate and CPU time. Usage: 09b_bench.py m n seed [mode]  (mode: rand|far)"""
import itertools, json, random, sys, time, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, bao_search as bs
CUT = 44.203237769873695 + 1e-6
def work(S):
    red, sets, spec = bs._W["red"], bs._W["sets"], bs._W["spec"]
    t0 = time.time()
    r = bs.rowgen_cutoff(red, spec, sets, [red.angles.index(a) for a in S], CUT, seed_stride=CUT + 1.0 and 10, max_iter=40)
    return dict(S=list(S), pruned=bool(r.get("pruned")), lb=r.get("lb", r.get("objective")), msg=r["message"], rounds=r.get("rounds"), t=time.time() - t0)
if __name__ == "__main__":
    m, n, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    allc = list(itertools.combinations(bs.CANDS, m)); random.Random(seed).shuffle(allc); allc = allc[:n]
    with Pool(4, initializer=bs.init_worker, initargs=(bs.load_pool(),)) as p:
        t0 = time.time(); out = p.map(work, allc, chunksize=1)
    for o in out: print(json.dumps(o))
    print("m", m, "pruned", sum(o["pruned"] for o in out), "/", len(out), "cpu/set", sum(o["t"] for o in out) / len(out), "wall", time.time() - t0)
