# Results summary: IMRT plan optimisation on the CORT prostate case

Group: Panav RG, Karthik Annadurai. Every number below comes from a file in `results/`, and every
plan quoted was re-verified against freshly loaded full-grid dose matrices (`src/verify.py`: coverage,
every dose cap including all 675,120 body voxels, recomputed objective). This page covers all three optimisation rounds (`results/improve/`). The report is `report/IMRT_Final_Report.pdf`.

## The story in four claims

1. **Realism on fixed beams is cheap.** A dose cap on *all* normal tissue costs **+1.37%** and removes
   hot spots of up to 125 Gy. A rectal limit (≤17% of the rectum above 50 Gy) costs a further **+0.28%**.
2. **Choosing the beams is where the gain is.** Against the easy plan (5 equispaced beams, 52.534):
   - **Proven optimal**, 5 beams: 47.205 (−10.1%) on the 36° grid, **44.203 (−15.9%)** on the 18° grid.
   - **Best found**, any 2° angle: **41.632 (−20.8%)** with 5 beams, **37.285 (−29.0%)** with 6, 35.028 (−33.3%) with 7.
   - **Against the best rotation** of the equispaced beams (45.782, the fair baseline) the 5-beam gain is **9.1%**.
   - Bladder goal of the brief (V30 ≤ 30%): the best 6-beam plan meets it **outside the targets** (27.9%) but not for the **whole bladder** (39.6%), because 16% of the bladder lies inside the targets (§4b).
   The best-found angles are not proven optimal; their intensities are (§3c).
3. **We have proofs where they are possible.** Optimal beams on the 36° grid (K = 3–6) and the 18° grid (K = 3, 4, 5),
   and a lower bound of **29.548** for every plan on the 180 angles, with any number of beams.
4. **The textbook MILP does not work here, and we can show why** (§3d). Its relaxation is essentially
   the all-beam LP, so its bound never moved. Enumeration solves the same problem exactly.

## 1. Data and verification

- Data: CORT prostate case (Craft et al. 2014): 180 beams, 25,404 beamlets, 184×184×90 grid, 3 mm voxels.
- **Check A** (all beamlets = 1): all 12 published min/mean/max doses match to ≤3×10⁻⁵.
  **Check B**: both published LPs match to 4 significant figures (`sanity_checks.csv`).
- **`verify.py`** recomputes `d = D x` independently of the solver, checks every constraint on the
  full grid and recomputes the objective. Every plan below passes (largest relative violation 1.2×10⁻⁹,
  tolerance 10⁻⁶; `final_comparison.csv`, `verification_summary.csv`, `improve/*/REPORT.md`).
- 18 tests (TG119 loader tests plus synthetic tests for row generation, the MILP relaxation and the
  voxel floor). `scripts/08_final_figures.py` re-verifies the five headline plans before plotting.
- **Second checker** (`scripts/10_independent_check.py`, shares no code with `src/`): every saved plan passes, and LP duality
  proves the intensities of the main plans optimal for their beams (gaps below 10⁻⁹).

## 2. Easy problem: LP on 5 equispaced beams (0°, 72°, 144°, 216°, 288°)

```
minimise    1·mean_Rectum(d) + 0.6·mean_Bladder(d) + 0.6·mean_BODY(d)
subject to  d_i ≥ 68 Gy (PTV 68),  d_i ≥ 56 Gy (PTV 56)
            d_i ≤ 74.8 Gy on the targets, rectum, bladder AND every other body voxel
            0 ≤ x_j ≤ 13,600
```

The body cap is 675,120 rows, so it is enforced by **row generation**: solve, recompute the dose on the
full grid, add the violated voxels, repeat. Each reduced LP is a relaxation, so a solution that violates
nothing is optimal for the full problem. It converged in 3 rounds using **5,785 of 675,120** body rows.

| | Without body cap | With body cap |
|---|---|---|
| Objective | 51.824 | **52.534** (+1.37%) |
| Max dose in normal tissue | 124.6 Gy | **74.8 Gy** |
| Rectum / bladder / body mean | 27.58 / 31.00 / 9.40 Gy | 28.23 / 31.29 / 9.22 Gy |
| Certificate | duality gap 9×10⁻¹³ | duality gap 1×10⁻¹¹ |

## 3. Hard problem: beam angle selection

```
same objective and constraints, over a candidate set of beams, plus
x_j ≤ x_max · y_b   (beamlet j in beam b),     Σ_b y_b ≤ K,     y_b ∈ {0,1}
```

A real treatment uses a handful of beams, each costing delivery time. The easy LP fixes them arbitrarily;
the hard model chooses them. It is a mixed-integer program, and for a *given* set of beams it is just an LP.

### 3a. Results at a glance (objective, lower is better; easy plan = 52.534)

| K beams | Proven, 36° grid (10 angles) | Proven, 18° grid (20 angles) | Best found, 2° angles | vs easy |
|---|---|---|---|---|
| 3 | 63.164 | **60.789** (90, 180, 270) | 60.181 (86, 186, 272) | +14.6% |
| 4 | 55.298 | **49.263** (54, 126, 180, 270) | 47.716 (62, 118, 178, 268) | −9.2% |
| 5 | 47.205 (108, 144, 180, 216, 252) | **44.203** (90, 126, 180, 198, 234) | **41.632** (90, 126, 172, 190, 240) | **−20.8%** |
| 6 | 44.066 (72, 108, 144, 180, 216, 252) | not proven (best 42.027) | **37.285** (84, 112, 130, 172, 190, 238) | **−29.0%** |
| 7 | | | 35.028 (74, 112, 130, 172, 190, 236, 270) | −33.3% |

The columns are different problems: more candidate angles can only lower the optimum.

Like for like, against equispaced beams of the same number (`improve/global/baselines.json`):

| K | Equispaced from 0° | Best rotation (offset) | Chosen beams | Gain vs best rotation |
|---|---|---|---|---|
| 5 | 52.534 | 45.782 (20°) | 41.632 | 9.1% |
| 6 | 49.814 | 49.788 (58°) | 37.285 | 25.1% |
| 7 | 42.716 | 38.682 (38°, partial scan) | 35.028 | 9.4% |

### 3b. What is certified, and how

**36° grid (10 candidates), K = 3…6.** All 792 K-subsets are ordinary LPs, each solved by row
generation over every target, organ and body row, and each verified on the full grid. The minimum per K
is the certified optimum (smaller subsets are dominated by supersets). Six 3-beam subsets are infeasible,
which is proven (their reduced LP is already infeasible). No subset is unresolved. 1.5 h on 4 cores.

**18° grid (20 candidates), K = 3 and K = 4: pruned enumeration.** C(20,3) = 1,140 and C(20,4) = 4,845
subsets. Each reduced LP is a relaxation, so if its value already exceeds the incumbent plan's value
(the cutoff), the subset cannot win, and its bound is recorded.

| K | Subsets | Solved | Pruned (bound > cutoff) | Infeasible | Unresolved | Optimum | Time |
|---|---|---|---|---|---|---|---|
| 3 | 1,140 | 0 new | 1,042 | 98 | **0** | 60.789 | ~20 min, 4 workers |
| 4 | 4,845 | 1 | 4,844 | 0 | **0** | 49.263 | 171 min, 4 workers |

For K = 4 the smallest recorded bound among pruned subsets is 49.2639, only 0.0013 above the optimum, so
the proof is tight. The old best-found plans for both K were already optimal. The certificate holds only
because no subset is unresolved (`results/improve/bao18/`, `results/improve/cert18/`).

**18° grid, K = 5: superset pruning** (`results/improve/cert18b/`). Removing beams can only raise the LP value, so when the
LP on a set of 6–8 beams is already worse than the incumbent, all its 5-beam subsets are ruled out at once. 3,010 LPs
covered all 15,504 subsets (1 solved, 15,503 pruned, **0 unresolved**; about 25 CPU hours). Optimum **44.203**, smallest
pruned bound 44.20397. `scripts/13_check_certificate.py` rechecked the coverage and re-proved 60 of the sets from the raw data.

### 3c. Best-found plans at 2° angles (angles not proven optimal)

Every candidate is an exact LP, dropped once its relaxation exceeds the incumbent. Round 1–2: coordinate descent from the
best grid plans (K = 5: 44.203 → 43.601 → 42.122 → 41.671 → 41.632). Round 3 (`results/improve/global/`): replace any beam by
any of the 180 angles, move two beams together, restart from other plans and from K±1 plans.

- **Stable:** for K = 3…7, no replacement of one beam by any other angle improves the plan (875 alternatives for K = 5, 1,044
  for K = 6, 1,211 for K = 7; each solved, ruled out by a bound or infeasible). For K = 4…7, moving two beams by up to ±6°
  each does not improve it either. This is strong local evidence, not a proof of global optimality.
- **Lower bound 29.548** for any plan with any number of the 180 beams (LP with all 25,404 beamlets, by row and column
  generation). Recomputed from the raw data and the multipliers by `scripts/11_check_global_bound.py`. The best 5- and 6-beam
  plans lie 41% and 26% above it; the bound is loose because it allows all 180 beams at once.

Dose metrics of the main plans (`final_comparison.csv`, Fig 8, Fig 10):

| | Easy (equispaced) | Proven 5 (36°) | Proven 5 (18°) | Best found 5 | Best found 6 |
|---|---|---|---|---|---|
| Objective | 52.534 | 47.205 | 44.203 | 41.632 | 37.285 |
| vs easy | | −10.1% | −15.9% | −20.8% | −29.0% |
| Rectum mean / V50 | 28.2 Gy / 18.7% | 22.9 Gy / 14.2% | 24.3 Gy / 14.2% | 22.1 Gy / 13.8% | 19.6 Gy / 12.6% |
| Bladder mean / V30 | 31.3 Gy / 52.0% | 31.3 Gy / 50.2% | 24.4 Gy / 33.9% | 23.6 Gy / 32.0% | 20.7 Gy / 27.9% |
| Body mean / max | 9.22 / 74.8 Gy | 9.25 / 74.8 Gy | 8.76 / 74.8 Gy | 8.91 / 74.8 Gy | 8.81 / 74.8 Gy |
| PTV 68 D95 | 68.61 Gy | 68.45 Gy | 68.60 Gy | 68.55 Gy | 68.55 Gy |

**Why the bladder gains** (`scripts/14_beam_contributions.py`): beams on the front-back axis pass through it. The 0° beam costs
the bladder 1.8 Gy per Gy to the tumour and the 180° beam 1.4, against 0.2–0.4 for most others. The 36° plan swaps 0° for 180°, so
its bladder dose does not fall. Free angles use 172° and 190° (0.55 and 0.7), lightly weighted for the tumour.

### 3d. Why the big-M MILP failed (a result, not a gap)

- **What happened:** capped, on every 3rd row, the MILP ran 600–1,800 s per K, explored 0, 0 and 87
  nodes for K = 3, 4, 5, and its own bounds were 32.03, 31.35 and 31.85, below the all-20-beam LP value (32.67; gaps 28–46%).
- **The reason:** in the relaxation `y_b` can be fractional. Take the all-20-beam optimum and set
  `y_b = max_j x_j / x_max`: all 20 beams stay available for a total budget of only **Σ y_b = 5.34**,
  because no beam comes near `x_max`. For K ≥ 6 the relaxation is the all-beam LP. For K ≤ 5 the
  bounds above were also far below the plan values.
- **What doesn't fix it:** tighter per-beamlet bounds, coarser rows. Branching on almost every binary
  would, and that is what enumeration does directly. Logs: `results/logs/`, `bao_sweep.json`.

## 4. Rectal dose-volume limit

The clinical form is "at most α of the rectum above t Gy". The exact model needs a binary per rectal
voxel (1,643). It never produced a feasible plan, so we used heuristics built on LPs (fix-and-resolve,
then an elastic swap search), labelled as **upper bounds** (feasible plans, not optima).
Each reported V50 is recomputed from `d = D x` on all 1,643 rectal voxels.

| Beam set | V50 with no limit | Tightest limit reached | Objective there | Price |
|---|---|---|---|---|
| Equispaced 5 | 18.7% | **15.76%** | 54.375 | +3.5% |
| Proven best 5 (36°) | 14.18% | **12.75%** | 48.864 | +3.5% |
| Best found 5 (2°) | 13.76% | **12.11%** | 47.085 | +13.1% |

Best found 5 in steps (`improve/dvc3/`): 13.5% → 41.644 (+0.03%), 13% → 42.050 (+1.0%), 12.75% → 42.514 (+2.1%),
12.5% → 42.877 (+3.0%), 12.11% → 47.085 (+13.1%). Bladder V30 rises from 32% to 39% on the way.
(At the original 17% limit, equispaced beams cost +0.28%: 52.683.) Fig 9 shows the full curves.

- **Beam choice dominates.** Both good beam sets beat the equispaced curve at every limit.
- **Proven floors** (fixed beams). Equispaced: V50 ≥ 1.22% (20 voxels forced above 50 Gy, each by minimising its dose over a
  relaxation). Best found 5: V50 ≥ 4.87% (80 voxels): the smallest total excess over 50 Gy is an LP, and one voxel
  can exceed by at most 24.8 Gy (`scripts/12_check_v50_floor.py`).
- **Open:** the lowest reachable V50 lies in [1.22%, 15.76%] for the equispaced beams and [4.87%, 12.11%] for the best 5. Failing
  to go lower is a heuristic failure, not a proof.
- **Counted outside the targets, the brief's own limits cost nothing on the best 6 beams.** The LP optimum already satisfies them,
  so it is also the optimum of the dose-volume MILP for those beams.

## 4b. The goals on whole organs (`whole_organ_metrics.csv`, `improve/robust/`)

121 of 1,764 rectal voxels and 1,888 of 11,596 bladder voxels lie inside the targets and always get at least 56 Gy. All other organ
figures on this page leave them out.

| | Easy | Proven 5 (36°) | Proven 5 (18°) | Best found 5 | Best found 6 |
|---|---|---|---|---|---|
| Rectum V50, outside / whole | 18.7% / 24.3% | 14.2% / 20.1% | 14.2% / 20.1% | 13.8% / 19.7% | 12.6% / 18.6% |
| Bladder V30, outside / whole | 52.0% / 59.8% | 50.2% / 58.3% | 33.9% / 44.7% | 32.0% / 43.1% | 27.9% / 39.6% |

Whole-bladder limit on the best 6 beams (`scripts/16_whole_bladder_goal.py`; feasible plans, so prices are upper bounds):

| Limit | Objective | Price |
|---|---|---|
| none (39.6%) | 37.285 | |
| 38% | 37.900 | +1.6% |
| 37% | 38.876 | +4.3% |
| 36% | 40.806 | +9.4% |
| 35% | not reached by the heuristic | |

**Proven floor** (`scripts/17_whole_bladder_floor.py`): 1,075 outside voxels are above 30 Gy in every feasible plan, and at least 149
more must be, so V30 ≥ 26.8%. The lowest reachable value lies in [26.8%, 36.0%]. The 30% goal is neither reached nor ruled out.

## 4c. Other weights (`improve/robust/weights.json`, `scripts/15_weights_and_organs.py`)

| Weights (rectum, bladder, body) | Easy | 20° rotation | Best found 5 | vs easy | vs rotation | Proven best 5 on the 36° grid |
|---|---|---|---|---|---|---|
| 1, 0.6, 0.6 (used) | 52.53 | 45.78 | 41.63 | −20.8% | −9.1% | 108, 144, 180, 216, 252 |
| 2, 0.6, 0.6 | 79.63 | 71.43 | 63.32 | −20.5% | −11.4% | same |
| 1, 1.2, 0.6 | 69.60 | 58.24 | 55.29 | −20.6% | −5.1% | 72, 144, 180, 216, 288 |
| 1, 0.6, 1.2 | 58.03 | 51.08 | 46.94 | −19.1% | −8.1% | same |
| 1, 1, 1 | 67.90 | 57.79 | 54.39 | −19.9% | −5.9% | 72, 144, 180, 216, 288 |

The gain over the easy plan is robust; the exact beams and the margin over the rotation depend on the weights. All 252 subsets were
solved for every weighting (1,260 LPs, 0 unresolved). The 20° rotation is the best one for the first weighting.

## 5. Price of realism (Fig 4, Fig 5, Fig 7, Fig 9, `before_after_body_cap.csv`)

| Added realism | Price |
|---|---|
| Normal-tissue cap (easy LP) | **+1.37%**; max body dose 124.6 → 74.8 Gy |
| Rectal limit ≤17% on equispaced beams | **+0.28%** |
| Rectal limit ≤12.75% on best-found 5 beams | **+2.1%** |
| Beam budget K=5 vs all 10 candidates (36° grid) | **+16.6%**, proven |
| Choosing 5 beams instead of fixing them | **−10.1%** (36°) and **−15.9%** (18°) proven, **−20.8%** best found |
| Same, against the best rotation of the equispaced beams | **−9.1%** best found |
| Choosing 6 beams, best found | **−29.0%** |

The cap matters most when beams are few: the earlier uncapped best plans reached 129–189 Gy in normal
tissue and rose 7–24% once the cap was imposed.

## 6. Limitations to state in the report

1. **Proofs cover the grids only:** 36° for K = 3…6, 18° for K = 3, 4, 5. Free-angle plans are best found.
2. **The free-angle plans are local optima** under one-beam replacement and small two-beam moves; a better plan that differs
   in several beams at once is possible.
3. **The rectal limit and the whole-bladder goal are bracketed, not solved** (§4, §4b), and none of our 5-beam plans with a limit meets bladder V30 ≤ 30%.
4. **Mean-dose objective with fixed weights (1, 0.6, 0.6).** The gain over the easy plan holds
   under four other weightings, but the best beams can change (§4c). The free-angle search was run for one weighting only.
5. **Clinical realism not modelled:** fluence smoothness and deliverability, robustness to setup error
   and organ motion, and more than one patient. The numbers belong to this one patient; the method does not.
6. The 5-beam base case follows the paper. Clinical IMRT usually uses 5–9 beams or arcs.

## 7. Changes from the brief (with reasons)

| Item | Brief | Used | Why |
|---|---|---|---|
| Normal-tissue dose | not capped | 74.8 Gy cap on all body voxels (row generation) | uncapped plans reached 125–189 Gy |
| `x_max` | 50 × 68 = 3,400 | 13,600 | 3,400 binds (78 beamlets at the bound, objective +4.7%) |
| Hard problem | dose-volume MILP | beam selection is the headline, solved by enumeration | the dose-volume MILP never produced a feasible point; the big-M beam MILP's bound never moved |
| Candidate beams | every 20° or 10° | 36° and 18° grids, then free 2° angles | both grids contain the easy plan's beams, so the easy plan is a feasible point |
| Rectum limit | ≤50% above 50 Gy | ≤17% originally, then down to 12.11% | 50% was already met; tighter limits found by the later sweeps |
| Bladder limit | ≤30% above 30 Gy | reported for all plans, imposed on the best 6 beams | met outside the targets, not for the whole bladder (§4b) |
| Solver | HiGHS via scipy | HiGHS via scipy and highspy | same engine; highspy re-solves after adding rows |

## 8. Suggested 10-minute talk

1. Problem and data (1 min): beams, beamlets, `d = Dx`, one CT slice (Fig 2).
2. We trust our numbers (1 min): the paper reproduced, every plan checked by two independent programs.
3. Easy LP plus realism on fixed beams (2 min): row generation, the cap's +1.4%, the rectal limit.
4. Hard model (1.5 min): one binary per beam; why the big-M MILP cannot work (§3d, two lines).
5. Exact answer (2 min): enumeration, superset pruning, Fig 7: proven vs best found, and the 29.548 bound.
6. Where the gain comes from (1.5 min): Fig 8, Fig 11 and the front-back axis.
7. Limits and next steps (1 min): §6; a tighter bound, beams chosen for the whole-bladder goal, more patients.

## Files

Figures: `fig1_dvh.png`, `fig2_dose_maps.png`, `fig3_fluence.png`, `fig4_price_of_realism.png`,
`fig5_sweep_K.png`, `fig6_rectum_distance.png` (first round); `fig7_beam_budget_final.png`,
`fig8_dvh_final.png`, `fig9_dvc_tradeoff_final.png`, `fig10_organ_means.png`, `fig11_dose_maps_final.png` (final round).
Tables: `final_comparison.csv`, `model_summary.csv`, `dose_table.csv`, `before_after_body_cap.csv`,
`verification_summary.csv`, `sanity_checks.csv`. Data: `enum/`, `improve/` (see `improve/README.md`),
`bao_sweep.json`, `swap_final.json`, `dvc_floor.json`, `results.json`.
