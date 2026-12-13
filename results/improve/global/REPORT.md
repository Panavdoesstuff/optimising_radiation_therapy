# Global fine-angle search (2-degree angles), round 3. Best-found plans, NOT certified optimal.

> **Update after the later runs (`search_log.txt`); these supersede the tables and the "not converged" notes below.**
> Final plans (`final.json`, `best_K*.npz`, checked by `independent_check.csv` and `optimality_check.csv`):
> K=3 60.181 (86,186,272), K=4 47.716 (62,118,178,268), K=5 41.632 (90,126,172,190,240),
> K=6 37.285 (84,112,130,172,190,238), K=7 35.028 (74,112,130,172,190,236,270).
> Stage `full`: each beam was replaced by every other of the 180 angles, with no improvement for any K. The K=3 cases that the log
> lists as "unresolved" are sets the solver reported infeasible.
> Stage `pair`: two beams moved by up to ±6° each, with no improvement for K=4 to 7.
> Baselines: all 30 rotations of the 6-beam equispaced plan are now solved; the best is 49.788 at offset 58.

Code: `scripts/09a_global_search.py` (modes `run`, `final`), `src/global_search.py` (worker evaluation with cutoff).
Cache: `evals.jsonl` here (156 solved LPs, 1894 pruned, 59 infeasible). Old caches (fine, fine2, bao18, enum) were loaded and never re-solved.
A pruned entry stores only a lower bound `lb` (a relaxation exceeded the cutoff); it is never used as an objective.

## Method
Exact LP per beam set (same as `fine_search.evaluate`, all-row generation) via `bao_search.rowgen_cutoff`, which stops once a relaxation exceeds the cutoff.
Cutoff = value of the current local plan, so only strictly improving candidates are solved in full.
Descent move set per sweep (best improvement): (a) replace any one beam by any multiple of 10 deg over the full circle; (b) shift any beam by +-2..14 deg (step 2);
(c) pair moves (two beams each shifted by +-2,4,6 deg) used in a polish phase on the top 3 plans; (d) K-1 best plus one beam anywhere (10 deg grid), and K+1 best minus one beam, used as starts.
Starts per K: current best, diverse top cached subsets (enum, bao18, fine, fine2), the K+-1 transfers above (kept only if value < incumbent+3), 8 random jittered well-spread sets.
Starts that are > 3 above the incumbent after 2 moves are abandoned. Opposed/near-opposed beams allowed.
Stages were time-boxed (the machine was loaded, load ~12-16, 30-100 s per LP, so far fewer LPs than planned).

## Results (verified on the full grid with `evaluate(verify_full=True)`; all constraints incl. 74.8 Gy body cap pass)
| K | old best | new best | beams (deg) | verified | max rel. violation |
|---|---|---|---|---|---|
| 3 | 60.181 | 60.181 (unchanged) | 86,186,272 | yes | 3.8e-12 |
| 4 | 47.717 | 47.717 (unchanged) | 62,122,174,270 | yes | 5.5e-12 |
| 5 | 41.632 | 41.632 (unchanged) | 90,126,172,190,240 | yes | 1.9e-11 |
| 6 | 37.736 | **37.362** (-1.0%) | 84,112,130,172,192,238 | yes | 3.4e-12 |
| 7 (new) | none | **35.193** | 72,110,130,172,192,238,270 | yes | 1.0e-10 |

Dose stats (mean Gy) are in `final.json`: K6 rectum 19.67, bladder 20.69, body 8.80, PTV_68 D95 68.58; K7 rectum 18.78, bladder 18.76, body 8.58, PTV_68 D95 68.48.
Plans: `best_K{3,4,5,6,7}.npz` (keys `x`, `angles`).

## Baselines (exact LP, `baselines.json`)
| K | equispaced offset 0 | best rotated equispaced | best of search (this report) |
|---|---|---|---|
| 5 | 52.534 (0,72,144,216,288) | 45.782 at offset 20 (20,92,164,236,308) | 41.632 |
| 6 | 49.814 (0,60,...,300) | 49.814 at offset 0 (scan found nothing better) | 37.362 |
| 7 | 42.716 (0,52,102,154,206,258,308) | 38.682 at offset 38 (38,90,140,192,244,296,346) | 35.193 |
K=5: all even offsets 0..70 solved (period 72, so complete). K=6: offsets 0..54 step 6, plus 2,4,6,8 refinement near the best and 60..66 (60 repeats offset 0); offsets 56,58 (= -4,-2) were not solved. K=7: offsets 0..50 step 6 plus step-2 refinement 34..42; angles rounded to even degrees.
Same-K comparison: K=5 search plan beats the best rotated equispaced by 4.15 (9.1%) and offset 0 by 10.9; K=6 by 12.45 (25%); K=7 by 3.49 (9.0%). Equispaced K=6 offset 0 (49.8) is worse than the best rotated K=5 (45.8): equispaced even-K plans contain opposed pairs.

## What was explored
- K=5 (priority): ~58 solved + ~900 pruned LPs. Descent with full-circle replacement + shifts from: the incumbent (local optimum under moves a+b: converged), (62,122,174,190,270) -> (62,122,174,190,268) converged, (126,172,194,236,270) -> descended into the incumbent. Pair-move polish of top plans: no improvement. K6/K4 transfer starts (e.g. 84,130,172,238,288 at 43.2; 10,62,122,174,270) were ranked but NOT descended (time ran out). Stage was interrupted once and resumed from cache.
- K=6: incumbent descent found a new basin: 288 -> 110 (37.410), then 110 -> 112 (37.362). Not converged: the last sweep was cut by the time budget. Other K=6 starts (K=5 best + added beam, 38.27 at +110, etc.) were not descended.
- K=7: 57 solved, 50 pruned. Starts from K=6 best + one beam (best: +270 = 35.70), descended to 35.193 by shifting 84 -> 72; not converged (time).
- K=4, K=3: incumbent is a local optimum under moves (a)+(b) (full-circle replacement on 10 deg grid plus +-14 shifts); pair-move polish and other starts were limited by time. No improvement.
## What was not explored
Full 2-degree resolution for beam replacement (10 deg grid then shifts to +-14 only), pair moves beyond +-6 deg, 3-beam moves, most random starts (they were evaluated only if below incumbent+3, i.e. almost none survived), K=7 only a single basin, no K=8/9.

## Convergence status
K3, K4, K5: local optimum under single replace/shift moves from the incumbent (converged); global optimality not shown, only a handful of other basins tried, and no start found a better one for K5.
K6 and K7: improved in the final minutes and NOT converged; a longer run would likely improve them further.
The K=5 plan being unchanged while K=6 improved supports the earlier note that the gain from a 6th beam is large; the K=6 improvement came from moving a beam off 288 to ~110, but the same move did not help K=5.
