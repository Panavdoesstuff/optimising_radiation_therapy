# IMRT plan optimisation on the CORT prostate case

Choose beamlet intensities `x` so the tumour gets its prescribed dose
(`d = D x`) while the rectum, bladder and the rest of the body get as little as possible.

Course project by Panav R G and Karthik Annadurai, Optimisation (AIT 203).

## Start here

| File | What it is |
|---|---|
| [`report/IMRT_Final_Report.pdf`](report/IMRT_Final_Report.pdf) | The report: problem, formulation, solutions, analysis |
| [`results/SUMMARY.md`](results/SUMMARY.md) | All findings and numbers on one page, with their source files |
| [`src/easy_lp.py`](src/easy_lp.py) | Easy problem: the LP and its row generation |
| [`src/hard_bao.py`](src/hard_bao.py) | Hard problem: beam selection (MILP and exact LP per beam set) |
| [`scripts/09b_certify18.py`](scripts/09b_certify18.py) | Proof that the best 5 beams on the 18° grid are optimal |
| [`scripts/10_independent_check.py`](scripts/10_independent_check.py) | Checks saved plans without using any project code |

| Result (lower is better) | Objective | vs easy | Status |
|---|---|---|---|
| Easy: 5 equispaced beams | 52.534 | | proven optimal (LP) |
| Hard: best 5 beams on the 18° grid | 44.203 | −15.9% | proven optimal |
| Hard: best 5 beams, any of 180 angles | 41.632 | −20.8% (−9.1% vs the best rotation) | best found |
| Hard: best 6 beams, any of 180 angles | 37.285 | −29.0% (−25.1% vs the best 6 equispaced beams) | best found |
| Any plan on these angles | ≥ 29.548 | | proven lower bound |

## The two problems

- **Easy problem (LP):** 5 fixed, equispaced beams. Minimise weighted mean dose to the rectum,
  bladder and body, subject to target coverage (68 / 56 Gy) and a 74.8 Gy cap on the targets, the
  organs and **all normal tissue** (the body cap is enforced by row generation).
- **Hard problem (integer): beam angle selection.** Choose at most K beams from a candidate set
  (one binary per beam). Solved **exactly by enumeration** on a 10-beam grid (every 36°): every
  K-subset is solved as an exact LP and verified, so the optimum is certified with zero gap.
  A big-M MILP was tried first; its relaxation collapses to the all-beam LP, so it never closed the
  gap (kept as evidence: `results/logs/`, `results/bao_sweep.json`).
- **Improvement rounds (`results/improve/`):** pruned enumeration proves the best 3, 4 and 5 beams on a finer 18° grid
  (5 beams: 44.203, **−15.9%** against the easy plan). A search over all 180 angles finds plans at **−20.8%** (5 beams) and
  **−29.0%** (6 beams); their angles are best found, not proven optimal. No plan on these angles can score below 29.548 (proven).
- **Realism on fixed beams:** a rectal dose-volume limit (≤17% of the rectum above 50 Gy) by
  fix-and-resolve, bracketed by the LP, plus a provable floor on how far that limit can go.
- **Clinical goals and weights (`results/improve/robust/`):** the best 6 beams meet the bladder goal (V30 ≤ 30%) outside the targets
  (27.9%) but not for the whole bladder (39.6%; best plan 36.0%, proven floor 26.8%). The gain over the easy plan stays at 19–21%
  under five weightings.

Rebuild the report with `sh report/build.sh` (needs `tectonic`).

## Install
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

`highspy` is used for warm-started LPs and the MILP warm start; without it the code falls back to
`scipy.optimize` (same HiGHS engine), more slowly.

## Data
CORT dataset (GigaDB 100110, Craft et al. 2014); read-only, never committed (~2 GB).
Default location `~/Downloads/{PROSTATE,TG119}`; override with `CORT_DATA_ROOT=/path`.
Paths, prescriptions, weights and candidate grids are in `src/config.py`.

## Run order (from the repo root)

| Script | What it does | Time |
|---|---|---|
| `scripts/00_inspect_data.py` | Confirms beam counts, beamlet totals, grid sizes | <1 min |
| `scripts/01_sanity_checks.py` | Reproduces the paper's "ones" doses and LPs → `sanity_checks.csv` | ~1 min |
| `scripts/02_run_easy.py` | Easy LP with the body cap, verified → `easy_solution.npz` | ~2 min |
| `scripts/03_run_hard.py` | Default: re-verifies all saved plans (`05_verify_all.py`). `RERUN=1`: rectum DVC plan + capped beam-selection MILP for K=3..5 | 5 min / ~5 h |
| `scripts/03b_enumerate.py` | Exact beam selection: all 792 subsets for K=3..6 on the 36° grid, 4 workers, resumable | ~1.5 h |
| `scripts/03c_dvc_floor.py` | Provable floor on the rectal V50 + limit sweep | ~2 h (budgeted) |
| `scripts/03d_swap_final.py` | Swap search on the 18° grid (uncertified) + final plan (best 5 + cap + rectum limit) | ~30 min |
| `scripts/early_rounds/06*.py` | Second round: 18° grid certification and swap search (06a), rectal-limit search and voxel floor (06b), fine-angle search (06c) | hours each |
| `scripts/early_rounds/07*.py` | K=4 certificate on the 18° grid (07a), fine-angle round 2 (07b), rectal limit on the good beams (07c) | hours each |
| `scripts/09a_global_search.py` | Free-angle search, round 3: stages such as `full:5:60` (try every angle for each beam) and `pair:5:60` (two-beam moves), minutes last; `final` re-verifies the best plans | hours |
| `scripts/09b_*.py` | K=5 certificate on the 18° grid by superset pruning, and its audit | ~25 CPU h |
| `scripts/09c_*.py` | Rectal limit on the best 5 beams; lower bound over all 180 beams | ~1–3 h each |
| `scripts/08_final_figures.py` | Re-verifies the headline plans, makes Fig 7–11 and `final_comparison.csv` | ~3 min |
| `scripts/10_independent_check.py` … `13_check_certificate.py` | Independent checks that import nothing from `src/`: plans and LP optimality (10), the all-angle bound (11), the rectal V50 floor (12), the K=5 certificate (13) | minutes to ~30 min |
| `scripts/14_beam_contributions.py` | Organ and tumour dose per beam of the main plans | ~1 min |
| `scripts/15_weights_and_organs.py` | `organs`: dose-volume figures on whole organs; `weights`: main beam sets and the full 36° enumeration under other weights | 1 min / ~2 h |
| `scripts/16_whole_bladder_goal.py`, `17_whole_bladder_floor.py` | Whole-bladder V30 limit on fixed beams: best plans found, and a proven floor | ~2 h / 15 min |
| `scripts/18_report_figures.py` | Dose maps with beam directions and DVHs for the report, from saved plans | 1 min |
| `scripts/04_analysis.py` | Figures and tables from saved solutions | ~5 min |
| `scripts/05_verify_all.py` | Re-verifies every saved plan on the full grid → `verification_summary.csv` | ~5 min |
| `.venv/bin/python -m pytest tests` | Loader tests (TG119) + synthetic tests (row generation, MILP relaxation, voxel floor) | <10 s |

## Outputs (`results/`)

| File | Contents |
|---|---|
| `SUMMARY.md` | Findings, numbers, limitations, changes from the brief |
| `sanity_checks.csv` | Published vs computed numbers |
| `bladder_by_slice.csv` | Mean bladder dose per slice for the main plans |
| `whole_organ_metrics.csv` | Rectum V50 and bladder V30 with and without the voxels inside the targets |
| `results.json` | Parameters, solver status and verification for the main plans |
| `enum/K{3..6}.jsonl`, `enum/best_K*.npz` | Every enumerated subset (objective, verification) and the optimum per K |
| `bao_sweep.json` | Capped MILP sweep K=3..5 (bounds, gaps) |
| `swap_final.json` | Swap search and final plan |
| `dvc_floor.json` | Proven-forced rectal voxels and the limit sweep |
| `fig1_dvh.png` … `fig6_rectum_distance.png` | DVHs, dose maps, fluence, price of realism, price of a beam budget, rectum vs PTV distance |
| `fig7_beam_budget_final.png` … `fig11_dose_maps_final.png`, `final_comparison.csv` | Final round: proven vs best-found beam budget, DVHs by structure, rectal-limit trade-off, organ mean doses, dose maps, metrics table |
| `improve/` | Second- and third-round runs, one folder per search (index: `improve/README.md`) |
| `model_summary.csv`, `dose_table.csv`, `before_after_body_cap.csv`, `verification_summary.csv` | Tables |
| `no_body_cap/` | The earlier run without the normal-tissue cap (only what the before/after comparison needs) |
| `logs/` | Logs of the MILP attempts (beam selection and rectal limit), kept as evidence |

## Layout
    src/config.py      paths, beam sets, prescriptions, weights, candidate grids
    src/io_cort.py     .mat loaders (scipy, with h5py fallback for v7.3), grid parser
    src/problem.py     stacked dose matrix, structure sets (raw / disjoint), cache
    src/easy_lp.py     LP model builder, body-cap row generation
    src/hard_bao.py    beam selection: reduced matrices, exact LP with all-row generation, MILP, heuristics
    src/hard_dvc.py    dose-volume limit: fix-and-resolve, provable voxel dose floor
    src/bao_search.py  pruned enumeration of beam subsets (cutoff on the reduced LP's bound)
    src/fine_search.py fine-angle (2°) coordinate descent
    src/dvc_improve.py rectal-limit search: elastic swap on a persistent LP
    src/global_search.py  round-3 free-angle search (bounded LP evaluation)
    src/dvc3.py        round-3 rectal-limit search and valid lower bounds
    src/globalbound.py all-180-beam LP by row and column generation
    src/solvers.py     MIP backend (scipy.milp or highspy)
    src/verify.py      independent full-grid feasibility / objective checks
    src/plots.py       figures
