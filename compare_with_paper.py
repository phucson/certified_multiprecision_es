#!/usr/bin/env python3
"""
Compare generated CSV files with the tables of the paper.

  python3 compare_with_paper.py --results results --supplement results_supplement

Exact agreement is required for Tables 2 to 4. For Table 4, paper_tables/table4.csv keeps the
original accounting of the adaptive row (realized widths, 1,194,715); the paper reports requested
widths (349,426), which check_revision.py verifies. Table 5 depends on a solver time limit, and
Table 7 is a Monte Carlo experiment, so both are compared within tolerances. Run times are
never compared. A missing CSV file is reported as SKIPPED. The exit code is 1 if any
comparison fails and 0 otherwise.
"""

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def paper(k):
    return read(os.path.join(HERE, "paper_tables", f"table{k}.csv"))


def table2(rows_main, rows_sup):
    bad = [r for r in rows_main + rows_sup if int(r["violations"]) != 0]
    return [f"violations: {r}" for r in bad]


def table3(rows):
    out = []
    for a, b in zip(paper(3), rows, strict=True):
        for key in ("m", "uniform_work", "two_parameter_work"):
            if int(a[key]) != int(b[key]):
                out.append(f"m={a['m']} {key}: paper {a[key]}, got {b[key]}")
    return out


def table4(rows):
    out = []
    for a, b in zip(paper(4), rows, strict=True):
        got = {"scenarios_refined": int(b["scenarios_refined"]), "pde_node_steps": int(b["actual_pde_node_steps"]),
               "model_work": round(float(b["model_work"]))}
        for key, v in got.items():
            if int(a[key]) != v:
                out.append(f"{a['policy']} {key}: paper {a[key]}, got {v}")
        if a["brackets_valid"] != b["refined_brackets_valid"] or (a["es_covered"] == "Yes") != (b["es_covered"] == "1"):
            out.append(f"{a['policy']}: containment differs")
    return out


def table5(rows):
    out = []
    for a, b in zip(paper(5), rows, strict=True):
        name = f"m={a['m']} eps={a['eps_ratio']} p={a['p']}"
        if a["core_K"] != b["core_K"]:
            out.append(f"{name} core size: paper {a['core_K']}, got {b['core_K']}")
        for key, tol in (("unif_x", 0.005), ("eq_x", 0.01)):
            if abs(float(a[key]) - float(b[key])) > tol * float(a[key]):
                out.append(f"{name} {key}: paper {a[key]}, got {b[key]}")
        if abs(float(a["heur_excess_pct"]) - float(b["heur_excess_pct"])) > 0.15:
            out.append(f"{name} heuristic excess: paper {a['heur_excess_pct']}, got {b['heur_excess_pct']}")
        if float(b["lt_gap_pct"]) > 0.3:
            out.append(f"{name} optimality gap: got {b['lt_gap_pct']}%")
    return out


def table6(rows):
    out = []
    for a, b in zip(paper(7), rows, strict=True):
        for x, y, tol in (("mean_total_paths", "mean_total_paths", 0.05), ("mean_width", "mean_interval_width", 0.05)):
            if abs(float(a[x]) - float(b[y])) > tol * float(a[x]):
                out.append(f"{a['policy']} {x}: paper {a[x]}, got {b[y]}")
        if abs(float(a["coverage_pct"]) - float(b["empirical_coverage_pct"])) > 10.0:
            out.append(f"{a['policy']} coverage: paper {a['coverage_pct']}, got {b['empirical_coverage_pct']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--supplement", default="results_supplement")
    a = ap.parse_args()
    r = lambda f: os.path.join(a.results, f)
    s = lambda f: os.path.join(a.supplement, f)
    jobs = [
        ("Table 2", table2, [r("suite1_theory_audit.csv"), s("table2_supplement.csv")]),
        ("Table 3", table3, [s("table3.csv")]),
        ("Table 4", table4, [r("suite2_pde_barrier_frtb.csv")]),
        ("Table 5", table5, [r("suite4_sensitivity_grid.csv")]),
        ("Table 7", table6, [r("suite3_crn_exotic_mc.csv")]),
    ]
    failed = False
    for name, fn, files in jobs:
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            print(f"{name}: SKIPPED (missing {', '.join(missing)})")
            continue
        problems = fn(*[read(f) for f in files])
        print(f"{name}: {'MATCH' if not problems else 'DIFFERS'}")
        for p in problems:
            print("   ", p)
        failed |= bool(problems)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
