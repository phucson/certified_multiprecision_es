#!/usr/bin/env python3
"""
Supplementary checks for "Certified Expected Shortfall under Multi-Precision Valuation".

Covers the rows of Table 2 and the experiment of Table 3 that are not produced by
frtb_multiprecision_benchmark.py. Place both files in one folder and run:

  python3 supplementary_checks.py --out-dir results_supplement

All generators use fixed seeds, and each check counts violations of the stated result.
"""

import argparse
import csv
import itertools
import os

import numpy as np
from scipy.optimize import brentq, minimize

from frtb_multiprecision_benchmark import (
    exact_worst_width, incremental_work, phi_m_at_t, screened_surrogate_with_cap_restoration,
    solve_lt_mioa, solve_overlapping_kkt, tail_m,
)

TOL = 1e-8


def random_brackets(rng, n, p_exact=0.15):
    l = rng.uniform(-3.0, 3.0, n)
    d = rng.uniform(0.1, 4.0, n) * (rng.random(n) > p_exact)
    return l, l + d, d


def check_lower_corner(seed=20260301):
    """Example 3.1: compare the lower corner with the worst case under partial and binary reveals."""
    rng = np.random.default_rng(seed)
    bad = strict = binary = 0
    for trial in range(9000):
        n = int(rng.integers(2, 7))
        m = int(rng.integers(1, n + 1))
        l = rng.integers(0, 12, size=n).astype(float)
        d = rng.integers(0, 10, size=n).astype(float)
        if trial < 6000:
            w = np.array([float(rng.integers(0, int(d[i]) + 1)) for i in range(n)])
        else:
            w = np.array([0.0 if rng.random() < 0.5 else d[i] for i in range(n)])
        corner = (tail_m(l + w, m) - tail_m(l, m)) / m
        worst = exact_worst_width(l, l + d, w, m)[0]
        bad += corner > worst + TOL
        if trial < 6000:
            strict += corner < worst - TOL
        else:
            binary += corner < worst - TOL
    return bad, strict, binary


def check_common_threshold(rng, trials):
    """Theorem 3.2: compare the oracle with enumeration of all half-integer locations."""
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(2, 4))
        m = int(rng.integers(1, n + 1))
        l = rng.integers(-3, 4, n).astype(float)
        d = rng.integers(0, 5, n).astype(float)
        w = np.array([rng.integers(0, int(k) + 1) for k in d], dtype=float)
        u = l + d
        grids = [np.arange(l[i], u[i] - w[i] + 0.01, 0.5) for i in range(n)]
        brute = max(tail_m(np.array(x) + w, m) - tail_m(np.array(x), m) for x in itertools.product(*grids)) / m
        bad += abs(brute - exact_worst_width(l, u, w, m)[0]) > TOL
    return bad


def check_deep_overlap(rng, trials):
    """Lemma 4.1: under deep overlap, W_m(w) <= eps if and only if Tail_m(w) <= m eps."""
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(2, 7))
        m = int(rng.integers(1, n + 1))
        eps = rng.uniform(0.1, 1.5)
        top = rng.random(n) < 0.5
        top[0] = True
        l = np.where(top, 0.0, -rng.uniform(0.0, 3.0, n))
        u = np.where(top, rng.uniform(0.0, 3.0, n), m * eps + rng.uniform(1e-3, 2.0, n))
        w = (u - l) * rng.uniform(0.0, 1.0, n) ** rng.choice([1, 3])
        gap = tail_m(w, m) - m * eps
        if abs(gap) > 1e-7:
            bad += (exact_worst_width(l, u, w, m)[0] <= eps) != (gap <= 0.0)
    return bad


def check_two_parameter(rng, trials):
    """Theorem 4.2: no general-purpose convex solution is cheaper; includes |V| < m."""
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(3, 6))
        m = int(rng.integers(1, n + 2))
        d = rng.uniform(0.5, 3.0, n)
        c = rng.lognormal(size=n)
        p = float(rng.choice([1.0, 1.5, 2.0]))
        k = min(m, n)
        target = rng.uniform(0.15, 0.9) * tail_m(d, k)
        w, _, _ = solve_overlapping_kkt(d, c, m, target, p)
        cost = lambda x: float(np.sum(c ** p * (x ** (-p) - d ** (-p))))
        cons = [{"type": "ineq", "fun": lambda x, s=list(s): target - x[s].sum()}
                for s in itertools.combinations(range(n), k)]
        res = minimize(cost, np.minimum(d, target / k), bounds=[(1e-3, b) for b in d],
                       constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
        feasible = tail_m(res.x, k) <= target + 1e-7
        bad += tail_m(w, k) > target + 1e-7
        bad += res.success and feasible and res.fun < cost(w) * (1.0 - 1e-4) - 1e-6
    return bad


def check_complete_profile(rng, trials):
    """Proposition 4.4(i): uniform clamping is feasible, and exceeding eps breaks m = 1 under strict overlap."""
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(2, 7))
        eps = rng.uniform(0.2, 1.0)
        l = -rng.uniform(0.0, 2.0, n)
        u = l.max() + eps + rng.uniform(0.05, 3.0, n)
        d = u - l
        w = np.minimum(d, eps)
        bad += any(exact_worst_width(l, u, w, m)[0] > eps + TOL for m in range(1, n + 1))
        i = int(rng.integers(n))
        w2 = w.copy()
        w2[i] = min(d[i], eps * 1.05)
        bad += exact_worst_width(l, u, w2, 1)[0] <= eps + TOL
    return bad


def check_cap_restoration(rng, trials):
    """Proposition 6.2: restoring caps leaves the worst-case width unchanged at no greater cost."""
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(3, 9))
        m = int(rng.integers(1, n))
        l, u, d = random_brackets(rng, n)
        t0 = np.sort(l)[::-1][m - 1]
        w = d * rng.uniform(0.02, 1.0, n)
        wr = np.where((d > 0) & (u - t0 <= w), d, w)
        bad += abs(exact_worst_width(l, u, wr, m)[0] - exact_worst_width(l, u, w, m)[0]) > TOL
        eps = rng.uniform(0.1, 0.9) * exact_worst_width(l, u, d, m)[0]
        if eps > 1e-3:
            c = rng.uniform(0.5, 3.0, n)
            _, wh = screened_surrogate_with_cap_restoration(l, u, c, m, eps, 2.0)
            bad += exact_worst_width(l, u, wh, m)[0] > eps + 1e-6
    return bad


def lb0_certificate(l, u, w, c, m, eps, p):
    """Proposition 6.4: map a feasible plan w to U; return (constraint slack, relaxed cost)."""
    d = u - l
    t0 = float(np.sort(l)[::-1][m - 1])
    U = np.minimum(np.maximum(l, t0), u - w) + w
    cost = 0.0
    for i in np.where((d > 0) & (u > t0))[0]:
        if l[i] >= t0:
            cost += c[i] ** p * ((U[i] - l[i]) ** (-p) - d[i] ** (-p))
            continue
        alpha = (u[i] - t0) / d[i]
        beta = brentq(lambda b: (p + 1) * b - b ** (p + 1) - p * alpha, 0.0, alpha)
        r, r_tan = U[i] - t0, beta * d[i]
        cost += (c[i] ** p * (r ** (-p) - d[i] ** (-p)) if r <= r_tan
                 else p * c[i] ** p * r_tan ** (-(p + 1)) * (u[i] - t0 - r))
    return tail_m(l, m) + m * eps - tail_m(U, m), cost


def check_lt_mioa(rng, trials):
    """Section 6: the plan is feasible, no searched feasible plan beats the lower bound, and
    every feasible plan maps to a feasible point of LB_0 at no greater cost."""
    bad = done = 0
    while done < trials:
        n = 4
        m = int(rng.integers(1, n + 1))
        l, u, d = random_brackets(rng, n)
        w0 = exact_worst_width(l, u, d, m)[0]
        if w0 < 0.2:
            continue
        done += 1
        eps = rng.uniform(0.25, 0.75) * w0
        c = rng.uniform(0.5, 3.5, n)
        r = solve_lt_mioa(l, u, c, m, eps, p=2.0, max_iters=12, gap_tol=1e-3)
        bad += exact_worst_width(l, u, r["w"], m)[0] > eps + 1e-6
        slack, relaxed = lb0_certificate(l, u, r["w"], c, m, eps, 2.0)
        bad += slack < -1e-6 or relaxed > r["ub"] * (1.0 + 1e-9) + 1e-6
        for _ in range(60):
            keep = rng.random(n) < 0.4
            s = rng.uniform(0.05, 1.0, n)
            lo, hi = 0.0, 1.0 / s.max()
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                if exact_worst_width(l, u, np.where(keep, d, d * s * mid), m)[0] <= eps:
                    lo = mid
                else:
                    hi = mid
            if lo > 1e-6:
                wq = np.where(keep, d, d * s * lo)
                k = incremental_work(wq, d, c, 2.0)
                slack, relaxed = lb0_certificate(l, u, wq, c, m, eps, 2.0)
                bad += k < r["lb"] - 1e-6 or slack < -1e-6 or relaxed > k * (1.0 + 1e-9) + 1e-6
    return bad


def table3(seed=20260401, n=1000, width=60.0, eps=0.25, p=2.0):
    c = np.random.default_rng(seed).lognormal(0.0, 1.0, n)
    uniform = float(np.sum((c / eps) ** p))
    rows = []
    for m in (10, 50, 200, 1000):
        w, nu, _ = solve_overlapping_kkt(np.full(n, width), c, m, m * eps, p)
        work = float(np.sum((c / w) ** p))
        rows.append({"m": m, "uniform_work": round(uniform), "two_parameter_work": round(work),
                     "ratio": round(work / uniform, 3), "nu": round(nu, 4), "max_width": round(float(w.max()), 4)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results_supplement")
    ap.add_argument("--seed", type=int, default=20261223)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    v, strict, binary = check_lower_corner()
    rows = [("Example 3.1", 6000, v)]
    print(f"Example 3.1: lower corner strictly suboptimal in {strict} of 6000 partial reveals "
          f"and {binary} of 3000 binary reveals")
    for name, fn, k in (
        ("Theorem 3.2", check_common_threshold, 20000), ("Lemma 4.1", check_deep_overlap, 20000),
        ("Theorem 4.2", check_two_parameter, 525), ("Proposition 4.4(i)", check_complete_profile, 3000),
        ("Proposition 6.2", check_cap_restoration, 5000), ("Section 6 (LT-MIOA)", check_lt_mioa, 374),
    ):
        rows.append((name, k, int(fn(rng, k))))
    for r in rows:
        print("%-22s instances=%6d violations=%d" % r)
    with open(os.path.join(a.out_dir, "table2_supplement.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("result", "instances", "violations")] + rows)

    t3 = table3()
    for r in t3:
        print(r)
    with open(os.path.join(a.out_dir, "table3.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(t3[0]))
        wr.writeheader()
        wr.writerows(t3)


if __name__ == "__main__":
    main()
