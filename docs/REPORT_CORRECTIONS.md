# Corrections to the final report (IMRT_Final_Report.pdf, 30 November 2026)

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
