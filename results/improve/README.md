# results/improve: second and third optimisation rounds

Most folders have a `REPORT.md` (method, tables, caveats); `cert18b/` and `dvc3/` are described below. All plans were re-verified on the full
grid with `src/verify.py`. "Certified" means every subset was resolved; everything else is best found.

| Folder | Scripts / module | What it holds |
|---|---|---|
| `bao18/` | `early_rounds/06a_*.py`, `src/bao_search.py` | 18° grid (20 candidates): K=3 certified at 60.789; multi-start swap search for K=4…6 |
| `dvc/` | `early_rounds/06b_*.py`, `src/dvc_improve.py` | rectal V50 limit on equispaced beams: 17% → 15.76%; proven floor 0.85% → 1.22%. The `0.15` row of `sweep_stA.json` is invalid |
| `fine/` | `early_rounds/06c_*.py`, `src/fine_search.py` | first fine-angle (2°) descent: K=5 → 41.632 |
| `cert18/` | `early_rounds/07a_enumerate18.py` | K=4 certified on the 18° grid at 49.263 (4,845 subsets, 0 unresolved); K=5 sample only |
| `fine2/` | `early_rounds/07b_*.py` | second fine-angle round: K=6 → 37.736, K=3 → 60.181; K=4, 5 confirmed local optima |
| `dvc2/` | `early_rounds/07c_*.py` | rectal limit sweep on the certified and best-found 5-beam sets down to 12.75% |
| `global/` | `09a_global_search.py`, `src/global_search.py` | round 3 free-angle search: K=4 → 47.716, K=5 41.632 unchanged, K=6 → 37.285, K=7 → 35.028; equispaced rotations (`baselines.json`) |
| `cert18b/` | `09b_*.py`, `13_check_certificate.py` | K=5 proven on the 18° grid at 44.203 (15,504 subsets, 0 unresolved) |
| `dvc3/` | `09c_*.py`, `src/dvc3.py`, `src/globalbound.py`, `11_`, `12_check_*.py` | rectal limit on the best 5 beams down to 12.11%; V50 floor 4.87%; lower bound 29.548 over all 180 beams |
| `robust/` | `15_`, `16_`, `17_*.py` | other objective weights (with the 36° grid proven again for each); whole-bladder V30 limit on the best 6 beams (best 36.0%, proven floor 26.8%) |

## cert18b: method
An LP on a larger beam set is a relaxation of the LP on each of its subsets. If the reduced LP on a set S of 6–8 beams exceeds
the incumbent (44.203238 + 1e-6), every 5-subset of S is ruled out. Sets were chosen greedily to cover the most open subsets.
`K5.jsonl` holds the 3,010 LP records, `audit_K5.json` the coverage audit, and `K5_summary.json` the independent check.

## dvc3: method
- **Plans** (`plan_B_a*.npz`): one LP with an excess variable per rectal voxel. Voxels are ranked
  by how much they need to exceed 50 Gy, the allowed number are freed, the rest are capped, and the LP is re-solved. The results
  are feasible plans, so upper bounds. `alpha_table_B.md` has the verified table.
- **V50 floor** (`floor_B.json`, `floor_check.log`): minimum total excess over 50 Gy divided by 24.8 Gy, the most one voxel can exceed.
- **All-angle bound** (`global_bound.json`, `global_duals.npz`): LP with all 180 beams by row and column generation. The bound is
  recomputed from the multipliers over all 25,404 beamlets, so it holds whatever the solver reports.

Final figures and the comparison table are made by `scripts/08_final_figures.py` into `results/`.
