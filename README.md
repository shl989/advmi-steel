# Safe Bayesian optimization for high-strength, ductile steels

Retrospective (pool-based) campaign on matminer's `steel_strength` table.
Goal: find steels with the highest yield strength while keeping elongation at or above 8%.
A query whose elongation is below 8% counts as a failed experiment.

Compared methods, 30 paired seeds, 30 queries per run (5 shared random starts included):

- `random`: uniform random selection
- `ei`: expected improvement on yield strength, no constraint
- `constrained_ei` (Safe EI): EI restricted to candidates whose predicted elongation
  (GP mean − 1 SD) is at least 8%

Design choices and their reasons are in `DECISIONS.md`. All settings are in `config.yaml`.

## Environment

Run inside WSL Ubuntu (or Linux/macOS) with conda.

```bash
conda env create -f environment.yml
conda activate advmi
```

The first run downloads `steel_strength` through matminer, so it needs internet access once.

## Reproduce

Run from the repository root, in this order:

```bash
python scripts/01_audit_pool.py            # pool audit -> results/pool_audit.txt
python scripts/02_run_campaign.py          # seed-0 pilot -> results/pilot_query_log.csv
python scripts/02_run_campaign.py --full   # 30 seeds x 3 methods, then evaluation
python scripts/03_diagnose.py              # post-hoc diagnosis, reads results only
python scripts/04_method_figures.py        # data figures for the method slides
```

The full run checks the budget, shared starts, query order and the Safe EI screen,
and stops with an error if any check fails.

## Outputs

| File | Content |
|---|---|
| `results/query_log.csv` | every query: seed, method, candidate, measurements, UTC time, source |
| `results/curves.csv` | best feasible strength and cumulative failures after each query |
| `results/summary.csv` | final comparison per method |
| `figures/best_so_far.png` | best feasible yield strength vs. queries (mean ± 1 SD) |
| `figures/failures.png` | cumulative elongation violations vs. queries (mean ± 1 SD) |
| `results/paired_ci.csv` | per-seed paired differences between methods, bootstrap 95% CI |
| `results/risk_by_strength.csv` | share of pool steels below 8% elongation by yield-strength bin |
| `figures/queried_points.png` | where each method queried in the strength–elongation plane |
| `figures/failure_diagnosis.png` | Safe EI: predicted elongation lower bound vs. measured |
| `figures/risk_by_strength.png` | failure share of the pool by yield-strength bin |
| `figures/pool_overview.png` | all 303 steels, threshold and the 14 target steels |
| `figures/target_histogram.png` | yield-strength histogram split by the elongation threshold |
| `figures/surrogate_parity.png` | GPs trained on 30 random steels: predicted vs. measured |
| `figures/selection_snapshot.png` | one logged Safe EI decision, recomputed and checked |
| `results/surrogate_check.csv` | R² and mean − 1 SD coverage behind the parity figure |

## Expected headline numbers

Pool: 303 steels (9 rows without elongation removed). Success = reaching the top 14
feasible steels (yield strength ≥ 1825.8 MPa).

| Method | Success rate | Best feasible yield (MPa, mean ± SD) | Failures per run (mean ± SD) |
|---|---|---|---|
| Safe EI | 28/30 | 2273 ± 237 | 6.3 ± 1.4 |
| EI | 27/30 | 2213 ± 244 | 11.6 ± 1.9 |
| Random | 23/30 | 2117 ± 299 | 4.0 ± 1.5 |

Seeds are fixed in `config.yaml`, so a rerun should reproduce these values.
A fresh clone run in a new environment reproduced every results CSV and figure exactly;
only `results/query_log.csv` and `results/pilot_query_log.csv` differ, in the `queried_at_utc` column.
