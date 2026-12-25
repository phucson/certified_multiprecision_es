#!/usr/bin/env python3
"""
Outer approximation with finite tail-set separation (Algorithm 2) on the Engine A portfolio.

For a violated upper set S, the block uses m binary-selected lower-tail entries of
b^S(w) (u_i - w_i on S, l_i elsewhere) and enforces Tail_m(b^S(w)) >= u(S) - m*eps.
Separation uses the common-threshold oracle on the active core and the top-m set at the
maximizing threshold. Lower bounds are HiGHS dual bounds. Times are wall-clock seconds.
Presolve is off: with presolve, HiGHS (SciPy 1.18.1) reported a wrong optimum for one master
problem of the configuration m = 20, ratio 0.10, p = 2 (a known feasible point was cheaper).

  python3 tailset_oa_core.py [--time-limit 60]
"""
import argparse, csv, time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
import frtb_multiprecision_benchmark as fb


def portfolio(N=2000, notional=10.0, safety=6.0):
    """Pilot brackets of Engine A (same seed and parameters as Suite 2)."""
    rng = np.random.default_rng(202609)
    S0, K, B, T, r0, sig0 = 100.0, 114.0, 80.0, 0.5, 0.035, 0.24
    base = notional * fb.bs_dao_put_exact(S0, K, B, T, r0, sig0)
    z = rng.standard_t(df=5, size=N)
    S = S0 * np.exp(-0.04 + 0.085 * z)
    sig = np.clip(sig0 * np.exp(0.20 * rng.standard_normal(N)), 0.11, 0.58)
    r = np.clip(r0 + 0.008 * rng.standard_normal(N), 0.0, 0.08)
    res = [fb._pde_pilot_dyadic((i, notional, base, float(S[i]), K, B, T, float(r[i]), float(sig[i]), safety)) for i in range(N)]
    return np.array([x[2] for x in res]), np.array([x[3] for x in res])


def separate(l, u, w, m):
    """Worst-case width sum m*W_m(w) and a maximizing upper tail set (tail-set representation)."""
    W, t = fb.fast_core_wm(l, u, w, m)
    r = np.maximum(u - w, l)
    x = np.minimum(np.maximum(l, t), r)
    S = np.argsort(-(x + w), kind="stable")[:m]
    b = l.copy(); b[S] = r[S]
    G = u[S].sum() - np.sort(b)[-m:].sum()
    return max(m * W, G), np.sort(S), abs(G - m * W)


def solve_tailset(l, u, c, m, eps, p, rel_gap=1e-3, time_limit=60.0):
    keep, l, u, c = fb.compress_active_core(l, u, c, m)
    d = u - l; n = len(l); v = np.flatnonzero(d > 1e-12); t0 = time.perf_counter()
    cost = lambda w: float(np.sum(c[v] ** p * (w[v] ** -p - d[v] ** -p)))
    dcost = lambda i, w: -p * c[i] ** p * w ** (-p - 1)
    _, inc = fb.screened_surrogate_with_cap_restoration(l, u, c, m, eps, p=p)
    U, L = cost(inc), 0.0
    lo = np.zeros(n); lo[v] = 0.98 * (d[v] ** -p + U / c[v] ** p) ** (-1 / p)
    a0 = l.min(); tang = [d.copy(), lo.copy(), inc.copy()]; blocks = []; it = 0; scale = 1.0 / U
    while time.perf_counter() - t0 < time_limit:
        it += 1
        nb = len(blocks); k = 2 * n + 2 * n * nb
        obj = np.zeros(k); obj[n:2 * n] = 1.0
        lb = np.zeros(k); ub = np.full(k, np.inf); lb[:n] = lo; ub[:n] = d; integ = np.zeros(k)
        R, C, V, rhs = [], [], [], []
        def add(idx, val, b):
            R.extend([len(rhs)] * len(idx)); C.extend(idx); V.extend(val); rhs.append(b)
        for z in tang:
            for i in v:
                g = dcost(i, z[i]) * scale
                add([i, n + i], [g, -1.0], g * z[i] - scale * c[i] ** p * (z[i] ** -p - d[i] ** -p))
        for a, S in enumerate(blocks):
            y = 2 * n + 2 * n * a; h = y + n; inS = np.zeros(n, bool); inS[S] = True
            integ[y:h] = 1; ub[y:h] = 1
            add(list(range(y, h)), [1.0] * n, m); add(list(range(y, h)), [-1.0] * n, -m)
            for i in range(n):
                top = (u[i] - lo[i] if inS[i] else l[i]) - a0
                add([h + i, y + i], [1.0, -top], 0.0)
                if inS[i]:
                    add([h + i, i], [1.0, 1.0], u[i] - a0)
            add(list(range(h, h + n)), [-1.0] * n, m * a0 + m * eps - u[S].sum())
        A = coo_matrix((V, (R, C)), shape=(len(rhs), k)).tocsc()
        left = max(1.0, time_limit - (time.perf_counter() - t0))
        res = milp(obj, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, -np.inf, rhs),
                   options={"mip_rel_gap": 0.25 * rel_gap, "time_limit": left, "presolve": False})
        bound = getattr(res, "mip_dual_bound", None)
        if bound is None and res.status == 0:
            bound = res.fun
        if bound is not None and np.isfinite(bound):
            L = max(L, bound / scale)
        if res.x is None or U - L <= rel_gap * U:
            break
        w = np.where(d > 1e-12, np.clip(res.x[:n], lo, d), 0.0)
        G, S, err = separate(l, u, w, m)
        assert err < 1e-7, err
        if G <= m * eps + 1e-9:
            if cost(w) < U: U, inc = cost(w), w.copy()
        else:
            # scale the refined widths until feasible, to improve the incumbent
            ref = w < d - 1e-9; s0, s1 = 0.5, 1.0
            trial = lambda s: np.where(ref, np.maximum(lo, w * s), d)
            for _ in range(25):
                s = 0.5 * (s0 + s1)
                if separate(l, u, trial(s), m)[0] <= m * eps: s0 = s
                else: s1 = s
            wt = trial(s0)
            if separate(l, u, wt, m)[0] <= m * eps:
                if cost(wt) < U: U, inc = cost(wt), wt
                tang.append(wt)
            if not any(np.array_equal(S, B) for B in blocks): blocks.append(S)
        tang.append(w)
        if U - L <= rel_gap * U: break
    assert L <= U * (1 + 1e-6), (L, U)
    L = min(L, U)
    return dict(ub=U, lb=L, gap=(U - L) / U, blocks=len(blocks), iters=it, time=time.perf_counter() - t0,
                feasible=separate(l, u, inc, m)[0] <= m * eps + 1e-7)


CONFIGS = [(20, .18, 1.0), (50, .18, 1.0), (100, .18, 1.0), (50, .10, 1.0), (50, .30, 1.0),
           (50, .18, 1.5), (50, .18, 2.0), (20, .10, 2.0), (100, .30, 1.5)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--out", default="tailset_oa_core_rerun.csv"); a = ap.parse_args()
    l, u = portfolio(); d = u - l
    rows = []
    for m, rat, p in CONFIGS:
        W, _ = fb.exact_worst_width(l, u, d, m); eps = round(rat * W, 4)
        c = np.where(d > 1e-12, d * 2880.0 ** (1.0 / p), 0.0)
        lt = fb.solve_lt_mioa(l, u, c, m, eps, p=p, max_iters=60, gap_tol=1e-3, time_limit_per_iter=a.time_limit / 4)
        ts = solve_tailset(l, u, c, m, eps, p, time_limit=a.time_limit)
        ok = max(lt["lb"], ts["lb"]) <= min(lt["ub"], ts["ub"]) * (1 + 1e-6)
        rows.append(dict(m=m, eps_ratio=rat, p=p, thr_ub=lt["ub"], thr_gap_pct=100 * lt["gap_rel"], thr_cuts=lt["cuts"], thr_sec=lt["time_sec"],
                         set_ub=ts["ub"], set_gap_pct=100 * ts["gap"], set_blocks=ts["blocks"], set_iters=ts["iters"], set_sec=ts["time"],
                         set_feasible=int(ts["feasible"]), bounds_consistent=int(ok)))
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in rows[-1].items()}, flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
