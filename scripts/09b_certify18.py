"""Certify the optimal K-beam set on the 18-degree grid (20 candidates) by superset pruning.

Fact used: the row-generation LP over a beam set S is a relaxation of every K-subset T of S (more columns can only lower the
optimum, and the reduced LP only has a subset of the dose rows). So if some reduced LP over S is reported optimal by HiGHS with
value > cutoff = best known ON-GRID objective + 1e-6, every K-subset of S has optimum > cutoff and is pruned at once.
An infeasible reduced LP over S proves every K-subset infeasible. Anything else (time-out, numerical trouble, max_iter) is
'unresolved' and never prunes. Supersets that do not prune ('relaxed_below') block all their own supersets (their value is
lower still). Greedy covering: batch-free, 4 workers kept busy; the next set is the one maximising
(open K-subsets inside S) * P(prune) / expected time, with P and time learnt per (size, #beams in 90..288) cell.

Usage: 09b_certify18.py K incumbent [--max-extra 3] [--wall-min N] [--sample-only]
Records (resumable): results/improve/cert18b/K{K}.jsonl, one line per LP set solved.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import itertools, json, sys, time, queue, argparse
from math import comb
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import config, bao_search as bs

OUT = config.RESULTS_DIR / "improve" / "cert18b"
CANDS = bs.CANDS
NB = len(CANDS)
GOOD = np.array([84 <= a <= 290 for a in CANDS])
PAIRS = list(itertools.combinations(range(NB), 2))
PAIRID = np.zeros((NB, NB), dtype=np.int64)
for _i, (_a, _b) in enumerate(PAIRS): PAIRID[_a, _b] = _i
LEVELS = [(40, 10), (300, 7), (600, 3)]     # (max_iter, seed_stride) per retry level for K-subsets


def work(a):
    S, cutoff, K, lv = a
    mi, ss = LEVELS[lv]
    red, sets, spec = bs._W["red"], bs._W["sets"], bs._W["spec"]
    t0 = time.time()
    beams = [red.angles.index(x) for x in S]
    r = bs.rowgen_cutoff(red, spec, sets, beams, cutoff, seed_stride=ss, max_iter=mi)
    rec = dict(angles=list(S), m=len(S), K=K, rounds=r.get("rounds"), status=r["message"], lv=lv, cutoff=cutoff)
    x_sel = None
    if r.get("pruned"):
        rec.update(outcome="pruned", lb=r["lb"])
    elif r["success"] and r["converged"]:
        rec.update(objective=r["objective"], max_body_dose=r["max_body_dose"])
        if len(S) == K:
            rec["outcome"] = "solved"
            v, x_sel = bs.verify_plan(S, r["x"], obj=r["objective"])
            rec.update(objective=v["objective_recomputed"], lp_objective=r["objective"], verified=bool(v["all_ok"]),
                       max_rel_violation=max(c.get("relative", 0.0) for c in v["checks"].values()))
        else:
            rec["outcome"] = "relaxed_below"          # superset optimum <= cutoff: does not prune
    elif (not r["success"]) and r["message"] == "Infeasible":
        rec["outcome"] = "infeasible"
    else:
        rec["outcome"] = "unresolved"
    rec["time"] = time.time() - t0
    return rec, x_sel


class Tables:
    """For every superset size m: all m-subsets of the grid as sorted index arrays, bitmasks, and the ids of the K-subsets inside."""
    def __init__(self, K, sizes):
        self.K, self.sizes = K, sizes
        self.t = {}
        for m in sizes:
            A = np.array(list(itertools.combinations(range(NB), m)), dtype=np.int64)
            masks = (1 << A).sum(1).astype(np.int64)
            cp = list(itertools.combinations(range(m), K))
            idx = np.zeros((len(A), len(cp)), dtype=np.int32)
            for j, c in enumerate(cp):
                idx[:, j] = self.rank(A[:, list(c)])
            g = GOOD[A].sum(1)
            self.t[m] = dict(A=A, masks=masks, idx=idx, g=g, tried=np.zeros(len(A), bool), blocked=np.zeros(len(A), bool))
        self.mask_to_row = {m: {int(k): i for i, k in enumerate(self.t[m]["masks"])} for m in sizes}
    def rank(self, A):  # combinatorial number system, A sorted ascending along axis 1
        r = np.zeros(A.shape[0], dtype=np.int64)
        for j in range(A.shape[1]):
            r += np.array([comb(int(v), j + 1) for v in range(NB)])[A[:, j]]
        return r
    def row(self, S):
        mask = sum(1 << CANDS.index(a) for a in S)
        return self.mask_to_row[len(S)][mask]


def prior_p(m, g, K):
    if m == K: return 0.97
    return 0.95 if g <= 3 else (0.6 if g == 4 else 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("K", type=int); ap.add_argument("incumbent", type=float)
    ap.add_argument("--max-extra", type=int, default=3)
    ap.add_argument("--wall-min", type=float, default=1e9)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    K = a.K; OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"K{K}{a.tag}.jsonl"
    sizes = list(range(K, K + a.max_extra + 1))
    t_start = time.time()
    T = Tables(K, sizes)
    NK = comb(NB, K)
    openK = np.ones(NK, bool)
    Kpass = {}                       # K-subset id -> highest level attempted
    inc = a.incumbent; best_saved = np.inf
    stats = {}                       # (m,g) -> [pruned, trials]
    tm = {m: [(9.0, 16.0, 35.0, 68.0, 100.0)[m - K], 2.0] for m in sizes}   # [mean, weight]
    nrec = 0
    hist = []                        # (m, beam-index tuple, pruned 0/1) for the logistic model
    model = {"W": None}
    def fit_model():
        # ridge logistic regression: logit P(prune) = b[m] + sum_{beam in S} w[beam]
        if len(hist) < 20: return
        n = len(hist); d = len(sizes) - 1 + NB + len(PAIRS)
        X = np.zeros((n, d)); y = np.zeros(n)
        for i, (m, A, yy) in enumerate(hist):
            X[i, m - K - 1] = 1.0
            for b in A: X[i, len(sizes) - 1 + b] = 1.0
            for a_, b_ in itertools.combinations(A, 2): X[i, len(sizes) - 1 + NB + PAIRID[a_, b_]] = 1.0
            y[i] = yy
        beta = np.zeros(d); lam = np.full(d, 1.0); lam[len(sizes) - 1 + NB:] = 4.0; lam[:len(sizes) - 1] = 0.01
        for _ in range(25):
            z = np.clip(X @ beta, -30, 30); pr = 1 / (1 + np.exp(-z))
            Hs = X.T @ (X * (pr * (1 - pr))[:, None]) + np.diag(lam)
            gr = X.T @ (pr - y) + lam * beta
            step = np.linalg.solve(Hs, gr); beta -= step
            if np.abs(step).max() < 1e-6: break
        model["W"] = beta
    def apply_record(rec):
        nonlocal openK, inc
        S = rec["angles"]; m = len(S); row = T.row(S); tb = T.t[m]
        tb["tried"][row] = True
        o = rec["outcome"]
        g = int(tb["g"][row])
        if o in ("pruned", "infeasible"):
            openK[tb["idx"][row]] = False
        if o == "solved":
            openK[tb["idx"][row][0]] = False
        if m == K:
            Kpass[int(tb["idx"][row][0])] = max(Kpass.get(int(tb["idx"][row][0]), -1), rec.get("lv", 0))
        if o == "relaxed_below":
            fm = int(tb["masks"][row])
            for mm in sizes:
                if mm > m:
                    t2 = T.t[mm]; t2["blocked"] |= ((t2["masks"] & fm) == fm)
        if m > K:
            hist.append((m, tuple(int(v) for v in tb["A"][row]), int(o in ("pruned", "infeasible"))))
            s = stats.setdefault((m, g), [0, 0]); s[1] += 1; s[0] += (o in ("pruned", "infeasible"))
            w = tm[m]; w[0] = (w[0] * w[1] + rec["time"]) / (w[1] + 1); w[1] += 1
        if o == "solved" and rec.get("verified") and rec["objective"] < inc:
            inc = rec["objective"]
    if f.exists():
        for l in f.read_text().splitlines():
            if l.strip():
                apply_record(json.loads(l)); nrec += 1
        print(f"resumed {nrec} records; open K-subsets {int(openK.sum())}", flush=True)
    # incumbent: best verified solved record on disk, else the given one
    fit_model()
    cutoff_of = lambda: inc + 1e-6
    print(f"K={K} total={NK} incumbent={inc} cutoff={cutoff_of()}", flush=True)

    def plan(virt, lv):
        """Return best candidate (S, score) or None, given virtual open mask."""
        best = None
        for m in sizes:
            if lv > 0 and m != K: continue
            tb = T.t[m]
            cov = virt[tb["idx"]].sum(1)
            ok = (cov > 0) & ~tb["blocked"]
            if m == K:
                kp = np.array([Kpass.get(int(i), -1) for i in tb["idx"][:, 0]]) if lv > 0 else None
                ok &= (kp < lv) if lv > 0 else ~tb["tried"]
            else:
                ok &= ~tb["tried"]
            if not ok.any(): continue
            gs = tb["g"]
            p = np.empty(len(gs))
            if model["W"] is not None and m > K:
                Wt = model["W"]
                z = Wt[m - K - 1] + Wt[len(sizes) - 1:len(sizes) - 1 + NB][tb["A"]].sum(1)
                Wp = Wt[len(sizes) - 1 + NB:]
                A_ = tb["A"]
                for ja, jb in itertools.combinations(range(m), 2):
                    z = z + Wp[PAIRID[A_[:, ja], A_[:, jb]]]
                p = np.clip(1 / (1 + np.exp(-z)), 0.02, 0.99)
            else:
                for g in np.unique(gs[ok]):
                    s = stats.get((m, int(g)), [0, 0])
                    p[gs == g] = (s[0] + 2 * prior_p(m, int(g), K)) / (s[1] + 2)
            sc = np.where(ok, cov * p / tm[m][0], 0.0)
            i = int(np.argmax(sc))
            if sc[i] > 0 and (best is None or sc[i] > best[1]):
                best = (i, sc[i], m)
        return best

    pool = Pool(a.workers, initializer=bs.init_worker, initargs=(bs.load_pool(),), maxtasksperchild=250)
    q = queue.Queue()
    inflight = {}                      # key -> (S, idxs)
    lv = 0
    stop = OUT / "STOP"
    deadline = t_start + a.wall_min * 60
    done_n = 0; last_print = time.time()
    while True:
        # fill
        while len(inflight) < a.workers + 1 and not stop.exists() and time.time() < deadline:
            virt = openK.copy()
            for _, ix in inflight.values(): virt[ix] = False
            b = plan(virt, lv)
            if b is None: break
            i, sc, m = b; tb = T.t[m]
            S = [CANDS[j] for j in tb["A"][i]]
            tb["tried"][i] = True
            ix = tb["idx"][i]
            inflight[tuple(S)] = (S, ix)
            pool.apply_async(work, ((S, cutoff_of(), K, lv),), callback=q.put, error_callback=lambda e: q.put(e))
        if not inflight:
            if stop.exists() or time.time() >= deadline: print("stopped early", flush=True); break
            if openK.sum() == 0: print("all K-subsets covered", flush=True); break
            lv += 1
            if lv >= len(LEVELS): print("no more retry levels; unresolved remain", flush=True); break
            print(f"advancing to retry level {lv}; open={int(openK.sum())}", flush=True)
            continue
        res = q.get()
        if isinstance(res, Exception):
            print("WORKER ERROR", repr(res), flush=True); raise res
        rec, x_sel = res
        inflight.pop(tuple(rec["angles"]), None)
        with open(f, "a") as fh: fh.write(json.dumps(rec) + "\n"); fh.flush(); os.fsync(fh.fileno())
        apply_record(rec); done_n += 1
        if rec["m"] > K and done_n % 5 == 0: fit_model()
        if rec["outcome"] == "solved" and rec.get("verified") and x_sel is not None and rec["objective"] < best_saved:
            best_saved = rec["objective"]
            np.savez(OUT / f"best_K{K}{a.tag}.npz", x=x_sel, angles=np.array(sorted(rec["angles"])))
            print(f"SOLVED {rec['angles']} obj={rec['objective']:.8f} verified={rec['verified']} inc={inc}", flush=True)
        if rec["outcome"] == "unresolved": print("UNRESOLVED", rec["angles"], rec["status"], flush=True)
        if time.time() - last_print > 60 or done_n % 25 == 0:
            last_print = time.time()
            print(f"[{(time.time()-t_start)/60:.1f} min] sets done {done_n} open {int(openK.sum())}/{NK} lv={lv} inc={inc:.6f} "
                  + " ".join(f"m{m}:{tm[m][0]:.0f}s" for m in sizes), flush=True)
    pool.terminate()
    print(f"FINISHED wall {(time.time()-t_start)/60:.1f} min, open {int(openK.sum())}", flush=True)

if __name__ == "__main__":
    main()
