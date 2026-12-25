# Certified Expected Shortfall under Multi-Precision Valuation

Replication code for the paper

> S. P. Nguyen. *Certified Expected Shortfall under Multi-Precision Valuation: Tail Sets,
> Adaptivity and Compute Allocation.*

Each scenario loss is known only through an interval that narrows as more computation is spent on
it. The code decides how much to refine each scenario so that the empirical Expected Shortfall is
certified to a given tolerance, wherever the refined intervals fall. All data are synthetic and are
generated from fixed seeds. No download is needed.

## Installation

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt pytest
```

PyTorch with CUDA is optional and is used only for the original GPU run of Table 7.

## Which file produces which result

| Paper | Script | Stored output |
|---|---|---|
| Table 1 | `tests/test_core.py` | none |
| Table 2 | `frtb_multiprecision_benchmark.py` (Suite 1), `supplementary_checks.py`, `anchored_exact.py` | `audit/suite1_theory_audit.csv`, `audit/table2_supplement.csv`, `audit/anchored.log` |
| Exhaustive checks, 30 small instances (Section 8.1), oracle timings (Table D.1) | `independent/` | `independent/*.txt` |
| Table 3 | `supplementary_checks.py` (seed 20260401) | `audit/table3.csv` |
| Table 4 | `frtb_multiprecision_benchmark.py` (Suite 2), then `instrument.py`, `revision.py`, `replay.py` | `audit/table4_v3.csv` |
| Table 5 | `frtb_multiprecision_benchmark.py` (Suite 4) | `paper_tables/table5.csv` |
| Replication under a time limit | `instrument.py`, `run_grid.py`, `verify_plans.py` | `audit/extended/`, `audit/plan_check.log` |
| Table 6 | `tailset_oa_core.py` | `audit/tailset_oa_core.csv` |
| Table 7 (GPU) | `frtb_multiprecision_benchmark.py --suite3-only` | `paper_tables/table7.csv` |
| CPU replication of Table 7 | `instrument.py`, `run_mc.sh`, `aggregate.py` | `audit/mc*/`, `audit/summary.txt` |

`paper_tables/` holds the original values. In Table 4 the model work of the adaptive policy is
evaluated at the requested widths (349,426). The original script evaluated it at the realized widths
(1,194,715), and `paper_tables/table4.csv` keeps that value. `check_revision.py` verifies both.

## Quick check of the stored results

```bash
python -m pytest
python verify_plans.py        # feasibility and cost of the nine stored plans
python check_revision.py      # stored outputs against the paper
python aggregate.py           # summary of the 400 stored CPU replications
python anchored_exact.py      # rational approximation scheme on ten instances
```

## Full rerun

Run this in a copy of the folder to keep the stored logs.

```bash
export OPENBLAS_NUM_THREADS=1
python supplementary_checks.py --out-dir audit
python -c 'import frtb_multiprecision_benchmark as f; f.run_suite1_theory_audit(False,"audit")'
python instrument.py
python -u -c 'import instrumented as f; f.run_suite2_and_suite4_pde(2000,50,1,False,"audit")' > audit/pde.log
python -u run_grid.py > audit/extended.log
python revision.py
python -u replay.py > audit/replay.log
python tailset_oa_core.py --out audit/tailset_oa_core.csv
bash run_mc.sh                # eight parallel workers; see the note below
python aggregate.py
python check_revision.py
```

`run_mc.sh` starts eight workers. On a smaller machine, remove the trailing `&` in the script to run
them one after another.

## What to expect

- Tables 2, 3 and 4 agree with the paper exactly, apart from run times.
- Table 5 uses a limit of 2 seconds per master problem, so its optimality gaps depend on the machine.
- Table 7 agrees statistically: CPU and GPU runs use different random number streams.
- `tailset_oa_core.py` switches HiGHS presolve off. With presolve, SciPy 1.18.1 returned an incorrect
  optimum for one master problem (m = 20, ratio 0.10, p = 2).

## Main functions

| Function | Result in the paper |
|---|---|
| `exact_worst_width` | Theorem 3.4, O(N log N) certification oracle |
| `solve_overlapping_kkt` | Theorem 4.2, two-parameter allocation |
| `screened_surrogate_with_cap_restoration` | Propositions 6.1 and 6.2, heuristic plan |
| `compress_active_core` | Proposition 6.5, active-core compression |
| `solve_lt_mioa` | Section 6.3, threshold separation |
| `solve_tailset` (`tailset_oa_core.py`) | Algorithm 2, tail-set separation |
| `solve` (`anchored_exact.py`) | Theorem 6.7, rational approximation scheme |

`fptas_anchored_fixed_nu` implements an earlier fixed-multiplier scheme that is not in the paper.

## Limitations

The solvers stop at iteration and time limits, so the optimality gap must be checked for each run.
Lower bounds come from a floating-point solver. The PDE brackets are conservative error estimates,
not rigorous bounds; Section 8.3 of the paper checks them against closed-form prices.

## Citation and license

Please cite the paper and this repository (see `CITATION.cff`). Version 1.1.0 is archived on Zenodo:
[10.5281/zenodo.25635154](https://doi.org/10.5281/zenodo.25635154). The code is released under the MIT
License. Contact: Son P. Nguyen, sonnp.3393@ueh.edu.vn
