# Corrections to the final report (IMRT_Final_Report.pdf, 30 November 2026)

**All of these are applied in `report/main.tex` (compiled: `report/main.pdf`).** The list stays here as a
record of what changed from the 30 November PDF.

`scripts/check_report.py` checks 55 numbers from the report against the saved results in `results/`.
54 match as printed. The changes below bring the PDF in line with the results and the current repository.

## Must fix (a number is wrong)

| Where | Printed | Should be | Why |
|---|---|---|---|
| Abstract, last sentence | largest relative constraint violation 3.2 × 10⁻¹⁰ | **1.2 × 10⁻⁹** | 3.2 × 10⁻¹⁰ is the largest among the 2° plans only. The certified 6-beam plan on the 36° grid (44.066, Table 4) reaches 1.2 × 10⁻⁹ and the certified 4-beam plan 3.6 × 10⁻¹⁰ (`results/verification_summary.csv`). Every plan still passes the 10⁻⁶ tolerance. |
| §2, "An independent checker" | the largest relative violation among headline plans is 3.2 × 10⁻¹⁰ | **1.2 × 10⁻⁹** | Same as above. |

## Should update (the repository has changed since 30 November)

| Where | Printed | Suggested |
|---|---|---|
| §2, "An independent checker" | An automated suite of 18 tests (tests/) covers the loaders on the smaller TG119 case and the row-generation, MILP-relaxation and voxel-floor logic on synthetic problems. | An automated suite of 23 tests (tests/) covers the loaders on the smaller TG119 case, the row-generation, MILP-relaxation and voxel-floor logic on synthetic problems, and a synthetic phantom patient on which the whole method runs without the data. |
| §8, first paragraph | Tests run with python -m pytest tests in under 10 s. | Tests run with python -m pytest tests in under 10 s. Without the data, python scripts/demo.py runs the whole method on a synthetic phantom in about 40 s, and python scripts/check_report.py checks every number in this report against the saved results. GitHub Actions runs all three on every push. |
| §8, Table 9 | (five rows) | Add a row: "Data-free demo and checks / phantom / demo, check_report / demo/, (console)". |

## Optional (clarity)

| Where | Printed | Suggested |
|---|---|---|
| Figure 1 caption | Certified optima (blue) and best-found plans (orange); the dashed line is the equispaced 5-beam plan. | Certified optima (blue line: 36° grid; diamonds: 18° grid) and best-found plans (orange: 2° angles; yellow: 18° grid); the dashed line is the equispaced 5-beam plan. |
| §2, Table 1, check B | 4 sig. fig. | 4 sig. fig. (as published) |

The second row of the optional table only says why check B's error (4.3 × 10⁻⁴) is larger than check A's:
the published LP values are printed to 4 significant figures.

## Also changed in report/main.tex

- Abstract: the 28.2% headline compares 6 beams with the 5-beam baseline; it now leads with the like-for-like
  5-beam gain (20.8%) and gives 28.2% as "with six beams". Table 4's caption says the same.
- §5: new "Computational cost" table (Table 8): size, time and outcome of each method, from
  `results/model_summary.csv`, `results/bao_sweep.json` and the enumeration logs.
- References: added Ehrgott et al. (2008), Romeijn et al. (2003), Bortfeld and Schlegel (1993) and
  Huangfu and Hall (2018) where the report uses their ideas (IMRT optimisation, LP fluence model, beam
  orientation, HiGHS).
