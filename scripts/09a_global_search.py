"""Global fine-angle (2 deg) beam search with cutoff pruning and persistent cache.
Usage:  09a_global_search.py run  STAGE...   where STAGE is 'base' or 'K:minutes' (e.g. 5:60 6:55 4:25 3:20 7:40)
        09a_global_search.py run full:K:minutes   descend from the K-beam incumbent, trying EVERY even angle in place of each beam
        09a_global_search.py final
Cache: results/improve/global/evals.jsonl (objective, or lb for pruned candidates); old caches are reused, never re-solved.
A pruned value is a lower bound only and is never used as an objective."""
import json, sys, time, random, itertools, os
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from src import config, global_search

R = config.RESULTS_DIR
OUT = R / "improve" / "global"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "evals.jsonl"
NW = int(os.environ.get("NW", 4))
key = lambda a: tuple(sorted(int(x) % 360 for x in a))
OBJ, LB = {}, {}


def load_cache():
    srcs = [R / "improve/fine/evals.jsonl", R / "improve/fine2/evals.jsonl", R / "improve/bao18/search_cache.jsonl",
            CACHE] + [R / f"enum/K{k}.jsonl" for k in (3, 4, 5, 6)]
    for f in srcs:
        if not f.exists():
            continue
        for l in f.read_text().splitlines():
            try:
                d = json.loads(l)
            except Exception:
                continue
            k = key(d["angles"])
            if d.get("pruned"):
                LB[k] = max(LB.get(k, 0), d["lb"])
            else:
                o = d.get("objective", d.get("exact"))
                if o is not None and d.get("converged", True) is not False:
                    OBJ[k] = float(o)


def best(K):
    c = [(v, k) for k, v in OBJ.items() if len(k) == K]
    return min(c) if c else (None, None)


class Runner:
    def __init__(self):
        pool_rows = np.union1d(np.load(R / "bao_body_pool.npy"), np.load(R / "enum" / "pool_added.npy"))
        self.pp = Pool(NW, initializer=global_search.init_worker, initargs=(pool_rows,))
        self.log = open(CACHE, "a"); self.nnew = 0; self.npr = 0

    def ev(self, cands, cutoff=None, deadline=None):
        """Returns (dict key->objective for solved/cached candidates below-or-without cutoff, complete flag).
        Candidates whose value is known >= cutoff (cached objective or lb) are omitted."""
        keys = list(dict.fromkeys(key(c) for c in cands if len(set(key(c))) == len(c)))
        res, todo = {}, []
        for k in keys:
            if k in OBJ:
                if cutoff is None or OBJ[k] < cutoff:
                    res[k] = OBJ[k]
            elif cutoff is not None and LB.get(k, -1) >= cutoff:
                pass
            else:
                todo.append(k)
        inflight, i, complete = [], 0, True
        while i < len(todo) or inflight:
            while i < len(todo) and len(inflight) < NW and not (deadline and time.time() > deadline):
                inflight.append(self.pp.apply_async(global_search.evaluate_cutoff, ((list(todo[i]), cutoff),))); i += 1
            if i < len(todo) and deadline and time.time() > deadline and not inflight:
                complete = False; break
            time.sleep(0.2)
            for h in [h for h in inflight if h.ready()]:
                inflight.remove(h); o = h.get()
                k = key(o["angles"])
                self.log.write(json.dumps(o) + "\n"); self.log.flush()
                if o.get("pruned"):
                    LB[k] = max(LB.get(k, 0), o["lb"]); self.npr += 1
                elif "objective" in o:
                    OBJ[k] = o["objective"]; res[k] = o["objective"]; self.nnew += 1
                    print(f"   {list(k)} {o['objective']:.4f} ({o['time']:.0f}s)", flush=True)
        return res, complete


def cdist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def similar(a, b, tol=6):
    if len(a) != len(b):
        return False
    K = len(a)
    return any(np.mean([cdist(a[i], b[(i + r) % K]) for i in range(K)]) < tol for r in range(K))


def single_moves(cur):
    out = []
    for i in range(len(cur)):
        rest = cur[:i] + cur[i + 1:]
        for b in list(range(0, 360, 10)) + [(cur[i] + s) % 360 for s in range(-14, 15, 2) if s]:
            if b % 2 == 0 and b not in rest and b != cur[i]:
                out.append(sorted(rest + [b]))
    return out


def full_moves(cur):
    """Every single-beam replacement: any of the 180 angles in place of any one beam."""
    return [sorted(cur[:i] + cur[i + 1:] + [b]) for i in range(len(cur)) for b in range(0, 360, 2) if b not in cur]


def full_stage(rn, K, minutes):
    t_end = time.time() + 60 * minutes
    v, b = best(K); cur = list(b)
    print(f"=== full single-replacement K={K} {minutes} min; incumbent {v} {cur}", flush=True)
    while True:
        # cheap order: cached lower bounds first reject, then solve in small batches, moving as soon as one improves
        mv = [m for m in full_moves(cur) if OBJ.get(key(m), LB.get(key(m), -1)) < v - 1e-7]
        mv.sort(key=lambda m: (min(cdist(x, y) for x in set(m) - set(cur) for y in set(cur) - set(m)), key(m)))
        print(f"  {cur} {v:.6f}: {len(mv)} of {K * (180 - K)} replacements open", flush=True)
        moved = False
        for j in range(0, len(mv), 40):
            res, comp = rn.ev(mv[j:j + 40], cutoff=v - 1e-7, deadline=t_end)
            res = {k: o for k, o in res.items() if o < v - 1e-7}
            if res:
                k, v = min(res.items(), key=lambda kv: kv[1]); cur = list(k); moved = True
                print(f"  IMPROVED {cur} {v:.6f}", flush=True); break
            if not comp:
                print(f"=== full K={K} TIME OUT after {j} of {len(mv)}", flush=True); return
        if not moved:
            bad = [m for m in full_moves(cur) if OBJ.get(key(m), LB.get(key(m), -1)) < v - 1e-7]
            print(f"=== full K={K} {cur} {v:.9f}: {'CONVERGED, no single replacement improves' if not bad else f'{len(bad)} unresolved: {bad[:5]}'}", flush=True)
            return


def pair_moves(cur, steps=(-6, -4, -2, 2, 4, 6)):
    out = []
    for i, j in itertools.combinations(range(len(cur)), 2):
        for si in steps:
            for sj in steps:
                n = list(cur); n[i] = (n[i] + si) % 360; n[j] = (n[j] + sj) % 360
                if len(set(n)) == len(n):
                    out.append(sorted(n))
    return out


def descend(rn, start, deadline, inc, gap=3.0, use_pairs=False):
    cur = list(key(start)); r, _ = rn.ev([cur]); f = r.get(key(cur))
    if f is None:
        return cur, None, False
    it = 0
    while True:
        it += 1
        if it >= 3 and f > inc + gap:
            print(f"  abandon {cur} {f:.3f}", flush=True); return cur, f, False
        for gen in ([single_moves] + ([pair_moves] if use_pairs else [])):
            res, comp = rn.ev(gen(cur), cutoff=f - 1e-7, deadline=deadline)
            res = {k: v for k, v in res.items() if v < f - 1e-7}
            if res:
                k, v = min(res.items(), key=lambda kv: kv[1])
                cur, f = list(k), v; print(f"  IMPROVED {cur} {f:.4f}", flush=True); break
            if not comp:
                return cur, f, False
        else:
            return cur, f, True


def pair_stage(rn, K, minutes):
    """Two-beam moves (each by up to 6 degrees) plus single moves from the incumbent, until nothing improves."""
    v, b = best(K)
    print(f"=== pair moves K={K} {minutes} min; incumbent {v} {list(b)}", flush=True)
    c, f, conv = descend(rn, list(b), time.time() + 60 * minutes, v, use_pairs=True)
    print(f"=== pair K={K} {c} {f:.9f}: {'CONVERGED, no single or two-beam move improves' if conv else 'TIME OUT'}", flush=True)


def stage(rn, K, minutes):
    t_end = time.time() + 60 * minutes
    rng = random.Random(1000 + K)
    print(f"=== stage K={K} {minutes} min; incumbent {best(K)}", flush=True)
    v0, b0 = best(K)
    inc = v0
    starts = []
    if b0:
        starts.append((v0, list(b0)))
    # K -> K+1 / K+1 -> K transfers (cutoff = incumbent+3: only plausible starts kept)
    cut = (inc if inc else 1e9) + 3
    lo, hi = best(K - 1), best(K + 1)
    cands = []
    for v, b in ([lo] if lo[1] else []):
        cands += [sorted(list(b) + [a]) for a in range(0, 360, 10) if a not in b]
    if hi[1]:
        cands += [[x for x in hi[1] if x != d] for d in hi[1]]
    # random well spread sets
    for _ in range(8):
        off = rng.uniform(0, 360)
        cands.append(sorted({int(round((off + 360 * i / K + rng.uniform(-18, 18)) / 2) * 2) % 360 for i in range(K)}))
    # cached subsets: top diverse
    top = sorted((v, k) for k, v in OBJ.items() if len(k) == K)
    for v, k in top[:60]:
        if not any(similar(k, s[1]) for s in starts):
            starts.append((v, list(k)))
        if len(starts) >= 10:
            break
    res, _ = rn.ev(cands, cutoff=cut, deadline=t_end)
    for k, v in sorted(res.items(), key=lambda kv: kv[1])[:30]:
        if len(k) == K and not any(similar(k, s[1], 4) for s in starts):
            starts.append((v, list(k)))
    starts.sort(key=lambda t: t[0])
    print("starts:", [(round(v, 2), s) for v, s in starts[:20]], flush=True)
    optima = []
    for v, s in starts:
        if time.time() > t_end:
            break
        if any(similar(s, o) for o in optima) and s != (list(b0) if b0 else None):
            continue
        c, f, conv = descend(rn, s, t_end, best(K)[0])
        print(f"-> start {s} ({v:.3f}) end {c} {f} conv={conv}  incumbent {best(K)}", flush=True)
        if f is not None:
            optima.append(c)
    # pair-move polish of best few local optima
    for v, k in sorted((v, k) for k, v in OBJ.items() if len(k) == K)[:3]:
        if time.time() > t_end:
            break
        c, f, conv = descend(rn, list(k), t_end, best(K)[0], use_pairs=True)
        print(f"-> pair polish {list(k)} end {c} {f} conv={conv} incumbent {best(K)}", flush=True)
    print(f"=== end K={K} best {best(K)} new LPs {rn.nnew} pruned {rn.npr}", flush=True)


def equi(K, off):
    return sorted({int(round((off + 360 * i / K) / 2) * 2) % 360 for i in range(K)})


def baselines(rn):
    out = {}
    plan = {5: range(0, 72, 2), 6: range(0, 60, 2), 7: range(0, 52, 6)}
    for K, offs in plan.items():
        c = [equi(K, o) for o in offs]
        rn.ev(c)
        if K != 5:
            vals = {o: OBJ.get(key(equi(K, o))) for o in offs}
            ob = min(vals, key=lambda o: vals[o] if vals[o] is not None else 1e9)
            rn.ev([equi(K, o) for o in range(max(0, ob - 4), ob + 6, 2)])
    for K in (5, 6, 7):
        rows = {}
        for o in range(0, 72, 2):
            a = equi(K, o)
            if len(a) == K and key(a) in OBJ:
                rows[o] = dict(angles=a, objective=OBJ[key(a)])
        b = min(rows.items(), key=lambda kv: kv[1]["objective"])
        out[str(K)] = dict(offset0=rows.get(0), best_rotated=dict(offset=b[0], **b[1]),
                           all=rows, scan="all even offsets (complete)" if K in (5, 6) else "coarse step 6 plus step-2 refinement near the best")
    json.dump(out, open(OUT / "baselines.json", "w"), indent=1)
    for K in out:
        print("baseline K", K, "offset0", out[K]["offset0"], "best", out[K]["best_rotated"], flush=True)


def final():
    from src import fine_search
    pool_rows = np.union1d(np.load(R / "bao_body_pool.npy"), np.load(R / "enum" / "pool_added.npy"))
    fine_search.init_worker(pool_rows)
    old = {3: 60.181, 4: 47.717, 5: 41.632, 6: 37.736}
    fin = {}
    for K in (3, 4, 5, 6, 7):
        v, b = best(K)
        if b is None:
            continue
        o, x = fine_search.evaluate(list(b), verify_full=True)
        o.pop("P", None)
        o["old_best"] = old.get(K)
        fin[str(K)] = o
        np.savez(OUT / f"best_K{K}.npz", x=x, angles=np.array(o["angles"]))
        print(K, o["angles"], o["objective"], o.get("verified"), o.get("max_rel_violation"), flush=True)
        json.dump(fin, open(OUT / "final.json", "w"), indent=1)


if __name__ == "__main__":
    load_cache()
    if sys.argv[1] == "final":
        final(); sys.exit()
    rn = Runner()
    for s in sys.argv[2:]:
        if s == "base":
            baselines(rn)
        elif s.startswith("pair:"):
            _, K, m = s.split(":"); pair_stage(rn, int(K), float(m))
        elif s.startswith("full:"):
            _, K, m = s.split(":"); full_stage(rn, int(K), float(m))
        else:
            K, m = s.split(":"); stage(rn, int(K), float(m))
    print("DONE", flush=True)
