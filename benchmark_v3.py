#!/usr/bin/env python3
"""
Multi-precision Expected Shortfall benchmark suite.

Accompanies "Certified Expected Shortfall under Multi-Precision Valuation: Tail Sets,
Adaptivity and Compute Allocation".

  Suite 1  Verification of selected structural results (part of Table 2).
  Suite 2  Engine A, barrier-put PDE book (Table 4).
  Suite 3  Engine B, short-put book under persistent CRN (Table 7): K = 40, S_0 = 44,
           pilot k_0 = 64, eps = 0.35, and the sample-size ladder
           G = {ceil(64 * 1.5^q) : q = 0..20} with L_EB = ln(4 |G| N / alpha_fail).
  Suite 4  Nine-configuration sensitivity grid (Table 5).

The remaining rows of Table 2 and the experiment of Table 3 are in supplementary_checks.py.
PyTorch with CUDA is used for Suite 3 when available; otherwise NumPy is used.

  python3 frtb_multiprecision_benchmark.py --mode full --workers 16 --out-dir results
  python3 frtb_multiprecision_benchmark.py --mode full --suite3-only --out-dir results
"""

import argparse
import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, brentq, milp
from scipy.stats import norm

HAS_TORCH_CUDA = False
TORCH_DEVICE_NAME = "CPU (Vectorized NumPy/SciPy)"
try:
    import torch
    if torch.cuda.is_available():
        HAS_TORCH_CUDA = True
        TORCH_DEVICE_NAME = torch.cuda.get_device_name(0)
except Exception:
    torch = None


# ==============================================================================
# PART 1: O(N log N) TWO-TREE ORACLE, KKT, FPTAS, CAP RESTORE & LT-MIOA
# ==============================================================================

def tail_m(arr: np.ndarray, m: int) -> float:
    if m <= 0:
        return 0.0
    n = len(arr)
    if m >= n:
        return float(np.sum(arr))
    return float(np.sum(np.partition(arr, n - m)[n - m:]))


def phi_m_at_t(l: np.ndarray, u: np.ndarray, w: np.ndarray, t: float, m: int) -> float:
    x = np.minimum(np.maximum(l, t), u - w)
    return tail_m(x + w, m) - tail_m(x, m)


def exact_worst_width(l: np.ndarray, u: np.ndarray, w: np.ndarray, m: int) -> Tuple[float, float]:
    """Theorem 3.4 deterministic O(N log N) two-tree sweep oracle over T_m(w)."""
    n = len(l)
    uw = np.maximum(u - w, l)  # exact arithmetic gives u - w >= l; guard against rounding when w = u - l
    l_m = float(np.partition(l, n - m)[n - m])
    uw_m = float(np.partition(uw, n - m)[n - m])

    stat_vals_raw = np.concatenate([l + w, u])
    order_stat = np.argsort(-stat_vals_raw, kind="mergesort")
    stat_sorted = stat_vals_raw[order_stat]
    pos_stat = np.empty(2 * n, dtype=int)
    pos_stat[order_stat] = np.arange(2 * n)
    pos_lw = pos_stat[:n]
    pos_u = pos_stat[n:]

    order_sh = np.argsort(-w, kind="mergesort")
    sh_sorted = w[order_sh]
    pos_w = np.empty(n, dtype=int)
    pos_w[order_sh] = np.arange(n)

    size = 1 << max(1, (2 * n - 1).bit_length())
    cnt1 = np.zeros(2 * size, dtype=int)
    sum1 = np.zeros(2 * size, dtype=float)
    min1 = np.full(2 * size, -1e300, dtype=float)
    for idx in range(2 * n):
        min1[size + idx] = stat_sorted[idx]
    for p_i in range(size - 1, 0, -1):
        min1[p_i] = min1[2 * p_i + 1] if min1[2 * p_i + 1] > -1e290 else min1[2 * p_i]

    cnt2 = np.zeros(2 * size, dtype=int)
    sum2 = np.zeros(2 * size, dtype=float)
    min2 = np.full(2 * size, -1e300, dtype=float)
    for idx in range(n):
        min2[size + idx] = sh_sorted[idx]
    for p_i in range(size - 1, 0, -1):
        min2[p_i] = min2[2 * p_i + 1] if min2[2 * p_i + 1] > -1e290 else min2[2 * p_i]

    def upd(cnt_arr, sum_arr, leaf_pos: int, dc: int, val: float):
        nd = size + leaf_pos
        cnt_arr[nd] += dc
        sum_arr[nd] += dc * val
        nd >>= 1
        while nd >= 1:
            cnt_arr[nd] = cnt_arr[2 * nd] + cnt_arr[2 * nd + 1]
            sum_arr[nd] = sum_arr[2 * nd] + sum_arr[2 * nd + 1]
            nd >>= 1

    def query_top_m_upper(t_val: float) -> float:
        rem = m
        tot = 0.0
        u1, u2 = 1, 1
        while (0 < u1 < size) or (0 < u2 < size):
            if u1 == 0 or cnt1[u1] == 0:
                u1 = 0
            if u2 == 0 or cnt2[u2] == 0:
                u2 = 0
            if u1 == 0 and u2 == 0:
                return tot
            L1 = (2 * u1) if (0 < u1 < size) else u1
            R1 = (2 * u1 + 1) if (0 < u1 < size) else 0
            L2 = (2 * u2) if (0 < u2 < size) else u2
            R2 = (2 * u2 + 1) if (0 < u2 < size) else 0

            v1 = min1[L1] if L1 > 0 else -1e300
            v2 = (min2[L2] + t_val) if (L2 > 0 and min2[L2] > -1e290) else -1e300

            if u2 == 0 or (u1 > 0 and v1 >= v2):
                if R2 > 0:
                    if cnt1[L1] + cnt2[L2] < rem:
                        tot += sum1[L1]
                        rem -= cnt1[L1]
                        u1 = R1
                    else:
                        u2 = L2
                else:
                    if cnt1[L1] >= rem:
                        u2 = 0
                        u1 = L1
                    else:
                        tot += sum1[L1]
                        rem -= cnt1[L1]
                        u1 = R1
            else:
                if R1 > 0:
                    if cnt2[L2] + cnt1[L1] < rem:
                        tot += sum2[L2] + cnt2[L2] * t_val
                        rem -= cnt2[L2]
                        u2 = R2
                    else:
                        u1 = L1
                else:
                    if cnt2[L2] >= rem:
                        u1 = 0
                        u2 = L2
                    else:
                        tot += sum2[L2] + cnt2[L2] * t_val
                        rem -= cnt2[L2]
                        u2 = R2

        c1_leaf = int(cnt1[u1]) if u1 >= size else 0
        c2_leaf = int(cnt2[u2]) if u2 >= size else 0
        val1 = stat_sorted[u1 - size] if c1_leaf > 0 else -1e300
        val2 = (sh_sorted[u2 - size] + t_val) if c2_leaf > 0 else -1e300
        if val1 >= val2:
            tk1 = min(rem, c1_leaf)
            tot += tk1 * val1
            rem -= tk1
            tk2 = min(rem, c2_leaf)
            tot += tk2 * val2
        else:
            tk2 = min(rem, c2_leaf)
            tot += tk2 * val2
            rem -= tk2
            tk1 = min(rem, c1_leaf)
            tot += tk1 * val1
        return tot

    low_vals_raw = np.concatenate([l, uw])
    order_low = np.argsort(-low_vals_raw, kind="mergesort")
    low_sorted = low_vals_raw[order_low]
    pos_low = np.empty(2 * n, dtype=int)
    pos_low[order_low] = np.arange(2 * n)
    pos_l_low = pos_low[:n]
    pos_uw_low = pos_low[n:]

    cntL = np.zeros(2 * size, dtype=int)
    sumL = np.zeros(2 * size, dtype=float)
    minL = np.full(2 * size, -1e300, dtype=float)
    for idx in range(2 * n):
        minL[size + idx] = low_sorted[idx]
    for p_i in range(size - 1, 0, -1):
        minL[p_i] = minL[2 * p_i + 1] if minL[2 * p_i + 1] > -1e290 else minL[2 * p_i]

    def query_top_m_lower(t_val: float, c_strad: int) -> float:
        rem = m
        tot = 0.0
        nd = 1
        strad_avail = c_strad
        while nd < size:
            Lc, Rc = 2 * nd, 2 * nd + 1
            mLc = minL[Lc]
            if strad_avail > 0 and t_val > mLc:
                if cntL[Lc] + strad_avail >= rem:
                    nd = Lc
                else:
                    tot += sumL[Lc] + strad_avail * t_val
                    rem -= (cntL[Lc] + strad_avail)
                    strad_avail = 0
                    nd = Rc
            else:
                if cntL[Lc] >= rem:
                    nd = Lc
                else:
                    tot += sumL[Lc]
                    rem -= cntL[Lc]
                    nd = Rc
        c_lf = int(cntL[nd])
        v_leaf = low_sorted[nd - size] if (nd - size < 2 * n and c_lf > 0) else -1e300
        if strad_avail > 0 and t_val >= v_leaf:
            tk = min(rem, strad_avail)
            tot += tk * t_val
            rem -= tk
        tkL = min(rem, c_lf)
        if tkL > 0:
            tot += tkL * v_leaf
            rem -= tkL
        if rem > 0 and strad_avail > 0 and t_val < v_leaf:
            tk = min(rem, strad_avail)
            tot += tk * t_val
        return tot

    cnt_straddle = 0
    for i in range(n):
        upd(cnt1, sum1, int(pos_lw[i]), 1, float(l[i] + w[i]))
        upd(cntL, sumL, int(pos_l_low[i]), 1, float(l[i]))

    events = []
    for i in range(n):
        events.append((float(l[i]), 0, i))
        events.append((float(uw[i]), 1, i))
    events.sort(key=lambda x: (x[0], x[1]))

    best_phi = -1.0
    best_t = l_m
    ev_idx = 0
    n_ev = len(events)
    while ev_idx < n_ev:
        t_cur = events[ev_idx][0]
        while ev_idx < n_ev and events[ev_idx][0] == t_cur:
            _, etype, idx_i = events[ev_idx]
            if etype == 0:
                upd(cnt1, sum1, int(pos_lw[idx_i]), -1, float(l[idx_i] + w[idx_i]))
                upd(cnt2, sum2, int(pos_w[idx_i]), 1, float(w[idx_i]))
                upd(cntL, sumL, int(pos_l_low[idx_i]), -1, float(l[idx_i]))
                cnt_straddle += 1
            else:
                upd(cnt2, sum2, int(pos_w[idx_i]), -1, float(w[idx_i]))
                upd(cnt1, sum1, int(pos_u[idx_i]), 1, float(u[idx_i]))
                cnt_straddle -= 1
                upd(cntL, sumL, int(pos_uw_low[idx_i]), 1, float(uw[idx_i]))
            ev_idx += 1

        if l_m - 1e-12 <= t_cur <= uw_m + 1e-12:
            phi_val = query_top_m_upper(t_cur) - query_top_m_lower(t_cur, cnt_straddle)
            if phi_val > best_phi:
                best_phi = phi_val
                best_t = t_cur

    return max(0.0, best_phi / m), best_t


def compress_active_core(l: np.ndarray, u: np.ndarray, c: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Active-Core Compression from N scenarios to K (|K| >= m)."""
    n = len(l)
    d = u - l
    t_under = float(np.partition(l, n - m)[n - m])
    keep_mask = (u > t_under + 1e-13) | ((d <= 1e-14) & (u >= t_under - 1e-13))
    keep_idx = np.where(keep_mask)[0]
    return keep_idx, l[keep_idx].copy(), u[keep_idx].copy(), c[keep_idx].copy()


def fast_core_wm(lK: np.ndarray, uK: np.ndarray, wK: np.ndarray, m: int) -> Tuple[float, float]:
    """Vectorized exact 2|K|-breakpoint evaluation on compressed Active Core K."""
    nK = len(lK)
    l_m = float(np.partition(lK, nK - m)[nK - m])
    uw = uK - wK
    uw_m = float(np.partition(uw, nK - m)[nK - m])
    ts = np.unique(np.concatenate([lK, uw]))
    ts = ts[(ts >= l_m - 1e-12) & (ts <= uw_m + 1e-12)]
    if len(ts) == 0:
        ts = np.array([l_m])
    X = np.minimum(np.maximum(lK[:, None], ts[None, :]), uw[:, None])
    XW = X + wK[:, None]
    p_vec = (np.sum(np.partition(XW, nK - m, axis=0)[nK - m:, :], axis=0) -
             np.sum(np.partition(X, nK - m, axis=0)[nK - m:, :], axis=0)) / m
    idx = int(np.argmax(p_vec))
    return max(0.0, float(p_vec[idx])), float(ts[idx])


def incremental_work(w: np.ndarray, d: np.ndarray, c: np.ndarray, p: float) -> float:
    mask = (d > 1e-14) & (w < d - 1e-14)
    if not np.any(mask):
        return 0.0
    wm = np.maximum(w[mask], 1e-15)
    return float(np.sum((c[mask] ** p) * (wm ** (-p) - d[mask] ** (-p))))


def solve_overlapping_kkt(
    d: np.ndarray, c: np.ndarray, m: int, target_sum: float, p: float
) -> Tuple[np.ndarray, float, float]:
    """Theorem 4.2 closed-form two-parameter solver (handles |V| < m cleanly)."""
    d = np.asarray(d, dtype=float)
    c = np.asarray(c, dtype=float)
    n = len(d)
    if m <= 0 or tail_m(d, min(m, n)) <= target_sum + 1e-12:
        return d.copy(), 0.0, 1e12

    pos = d > 1e-14
    n_pos = int(np.sum(pos))
    if n_pos == 0:
        return d.copy(), 0.0, 1e12

    d_pos = d[pos]
    c_pos = c[pos]
    cp = c_pos ** (p / (p + 1.0))

    def nu_given_kappa(kappa: float) -> float:
        if n_pos < m:
            return 0.0

        def g(nu: float) -> float:
            mk = d_pos > nu
            if not np.any(mk):
                return -float(m)
            return float(np.sum(np.minimum(1.0, (kappa * cp[mk] / nu) ** (p + 1.0)))) - float(m)

        lo = 1e-13
        if g(lo) <= 0.0:
            return 0.0
        hi = float(np.max(d_pos))
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if g(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def tail_res(kappa: float) -> float:
        nu = nu_given_kappa(kappa)
        w_full = np.zeros(n, dtype=float)
        w_full[pos] = np.minimum(d_pos, np.maximum(nu, kappa * cp))
        return tail_m(w_full, min(m, n)) - target_sum

    k_lo = 1e-13
    k_hi = float(np.max(d_pos / np.maximum(cp, 1e-15))) * 2.0 + 1.0
    while tail_res(k_lo) > 0.0:
        k_lo *= 0.1
    while tail_res(k_hi) < 0.0:
        k_hi *= 2.0

    kap_star = float(brentq(tail_res, k_lo, k_hi, xtol=1e-12, rtol=1e-12))
    nu_star = nu_given_kappa(kap_star)
    w_out = np.zeros(n, dtype=float)
    w_out[pos] = np.minimum(d_pos, np.maximum(nu_star, kap_star * cp))
    return w_out, nu_star, kap_star


def screened_surrogate_with_cap_restoration(
    l: np.ndarray, u: np.ndarray, c: np.ndarray, m: int, eps: float, p: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Safe Screening + Reach-Capped KKT + Exact Cap-Restoration Invariance."""
    n = len(l)
    d = u - l
    if exact_worst_width(l, u, d, m)[0] <= eps + 1e-12:
        return d.copy(), d.copy()

    t_under = float(np.partition(l, n - m)[n - m])
    active = (d > 1e-14) & (u > t_under + 1e-13)
    if not np.any(active):
        return d.copy(), d.copy()

    idx_A = np.where(active)[0]
    d_bar_A = np.minimum(d[idx_A], u[idx_A] - t_under)
    w_A, _, _ = solve_overlapping_kkt(d_bar_A, c[idx_A], min(m, len(idx_A)), m * eps, p)

    w_tilde = d.copy()
    w_tilde[idx_A] = w_A

    w_heur = w_tilde.copy()
    restore = (u[idx_A] - t_under) <= w_A + 1e-12
    w_heur[idx_A[restore]] = d[idx_A[restore]]
    return w_tilde, w_heur


def solve_lt_mioa(
    l: np.ndarray, u: np.ndarray, c: np.ndarray, m: int, eps: float, p: float = 1.0,
    max_iters: int = 10, gap_tol: float = 5e-4, time_limit_per_iter: float = 4.0
) -> Dict:
    """Exact Lazy-Threshold Mixed-Integer Convex Outer-Approximation (LT-MIOA) via HiGHS MILP."""
    t0 = time.perf_counter()
    d_full = u - l
    keep_idx, lK, uK, cK = compress_active_core(l, u, c, m)
    dK = uK - lK
    if fast_core_wm(lK, uK, dK, m)[0] <= eps + 1e-12:
        return {
            "w": d_full.copy(), "ub": 0.0, "lb": 0.0, "gap_rel": 0.0,
            "cuts": 0, "iters": 0, "core_size": len(lK), "time_sec": time.perf_counter() - t0
        }

    nK = len(lK)
    var_idx = np.where(dK > 1e-14)[0]
    nV = len(var_idx)

    _, wK_best = screened_surrogate_with_cap_restoration(lK, uK, cK, m, eps, p)
    ub_best = incremental_work(wK_best, dK, cK, p)

    t_under = float(np.partition(lK, nK - m)[nK - m])
    l_min = float(np.min(lK)) - 1.0
    u_max = float(np.max(uK)) + 1.0

    dV = dK[var_idx]
    cV = np.maximum(cK[var_idx], 1e-12)
    wV_lb = ((dV ** (-p)) + max(ub_best, 1e-9) / (cV ** p)) ** (-1.0 / p)
    wV_lb = np.minimum(dV, np.maximum(wV_lb * 0.98, 1e-8))

    supp_pts = [
        list(np.geomspace(wV_lb[q], dV[q], 14)) + [float(np.clip(wK_best[var_idx[q]], wV_lb[q], dV[q]))]
        for q in range(nV)
    ]

    cut_thresholds = [t_under]
    lb_global = 0.0
    iters_done = 0
    core_to_q = {int(var_idx[q]): q for q in range(nV)}

    for it in range(max_iters):
        iters_done = it + 1
        col_lb = list(wV_lb) + [0.0] * nV
        col_ub = list(dV) + [ub_best * 1.5 + 10.0] * nV
        col_obj = [0.0] * nV + [1.0] * nV
        col_int = [0] * (2 * nV)
        n_vars = 2 * nV

        rows_A, rows_lb, rows_ub = [], [], []

        def add_row(entries: dict, rlb: float, rub: float):
            rows_A.append(entries)
            rows_lb.append(rlb)
            rows_ub.append(rub)

        for q in range(nV):
            cp_q = float(cV[q] ** p)
            d_inv_p = float(dV[q] ** (-p))
            for w0 in supp_pts[q]:
                w0 = float(np.clip(w0, wV_lb[q], dV[q]))
                f0 = cp_q * (w0 ** (-p) - d_inv_p)
                df0 = -p * cp_q * (w0 ** (-(p + 1.0)))
                add_row({nV + q: 1.0, q: -df0}, f0 - df0 * w0, np.inf)

        for t_k in cut_thresholds:
            nu_col = n_vars
            col_lb.append(l_min)
            col_ub.append(u_max)
            col_obj.append(0.0)
            col_int.append(0)
            n_vars += 1

            e_cols = {}
            for i in range(nK):
                ec = n_vars
                e_cols[i] = ec
                col_lb.append(0.0)
                col_ub.append(u_max - l_min)
                col_obj.append(0.0)
                col_int.append(0)
                n_vars += 1

            hi_idx = [i for i in range(nK) if lK[i] >= t_k - 1e-12]
            lo_idx = [i for i in range(nK) if lK[i] < t_k - 1e-12]
            r_need = m - len(hi_idx)

            for i in hi_idx:
                q = core_to_q.get(i, -1)
                if q == -1:
                    add_row({e_cols[i]: 1.0, nu_col: 1.0}, float(uK[i]), np.inf)
                else:
                    add_row({e_cols[i]: 1.0, q: -1.0, nu_col: 1.0}, float(lK[i]), np.inf)

            for i in lo_idx:
                q = core_to_q.get(i, -1)
                if q == -1 or uK[i] <= t_k + 1e-12:
                    add_row({e_cols[i]: 1.0, nu_col: 1.0}, float(uK[i]), np.inf)
                else:
                    zc = n_vars
                    col_lb.append(0.0)
                    col_ub.append(1.0)
                    col_obj.append(0.0)
                    col_int.append(1)
                    n_vars += 1
                    cap_ik = float(uK[i] - t_k)
                    dq = float(dK[i])
                    add_row({q: 1.0, zc: -(dq - cap_ik)}, -np.inf, cap_ik)
                    add_row({q: 1.0, zc: -cap_ik}, 0.0, np.inf)
                    add_row({e_cols[i]: 1.0, q: -1.0, nu_col: 1.0, zc: dq}, float(t_k), np.inf)
                    add_row({e_cols[i]: 1.0, nu_col: 1.0, zc: -dq}, float(uK[i]) - dq, np.inf)

            tail_row = {nu_col: float(m)}
            for i in range(nK):
                tail_row[e_cols[i]] = 1.0

            if r_need <= 0:
                top_hi_sum = float(np.sum(np.sort(lK[hi_idx])[-m:]))
                add_row(tail_row, -np.inf, top_hi_sum + m * eps)
            else:
                fixed_L_sum = float(np.sum(lK[hi_idx]))
                y_sum_row = {}
                for i in lo_idx:
                    q = core_to_q.get(i, -1)
                    yc = n_vars
                    col_lb.append(0.0)
                    col_ub.append(1.0)
                    col_obj.append(0.0)
                    col_int.append(1)
                    n_vars += 1
                    lc = n_vars
                    max_l_shift = max(0.0, float(min(t_k, uK[i]) - l_min))
                    col_lb.append(0.0)
                    col_ub.append(max_l_shift)
                    col_obj.append(0.0)
                    col_int.append(0)
                    n_vars += 1

                    y_sum_row[yc] = 1.0
                    tail_row[lc] = -1.0
                    add_row({lc: 1.0, yc: -max_l_shift}, -np.inf, 0.0)
                    if q != -1:
                        add_row({lc: 1.0, q: 1.0}, -np.inf, float(uK[i] - l_min))

                add_row(y_sum_row, float(r_need), float(r_need))
                add_row(tail_row, -np.inf, fixed_L_sum + r_need * l_min + m * eps)

        r_idx, c_idx, vals = [], [], []
        for r_i, d_row in enumerate(rows_A):
            for c_j, v_ij in d_row.items():
                r_idx.append(r_i)
                c_idx.append(c_j)
                vals.append(v_ij)
        A_mat = sp.csc_matrix((vals, (r_idx, c_idx)), shape=(len(rows_A), n_vars))

        res = milp(
            c=np.array(col_obj),
            integrality=np.array(col_int),
            bounds=Bounds(np.array(col_lb), np.array(col_ub)),
            constraints=LinearConstraint(A_mat, np.array(rows_lb), np.array(rows_ub)),
            options={"mip_rel_gap": max(1e-5, 0.25 * gap_tol), "time_limit": time_limit_per_iter}
        )
        if not res.success and res.x is None:
            break

        if hasattr(res, "mip_dual_bound") and res.mip_dual_bound is not None:
            lb_global = max(lb_global, float(res.mip_dual_bound))
        elif res.status == 0:
            lb_global = max(lb_global, float(res.fun))

        wV_sol = np.clip(res.x[:nV], wV_lb, dV)
        for q in range(nV):
            supp_pts[q].append(float(wV_sol[q]))

        wK_sol = dK.copy()
        wK_sol[var_idx] = wV_sol
        wm_sol, t_viol = fast_core_wm(lK, uK, wK_sol, m)
        cost_sol = incremental_work(wK_sol, dK, cK, p)

        if wm_sol <= eps + 1e-9:
            if cost_sol < ub_best:
                ub_best = cost_sol
                wK_best = wK_sol.copy()
        else:
            if min(abs(t_viol - tk) for tk in cut_thresholds) > 1e-7:
                cut_thresholds.append(t_viol)
            ref_m = wV_sol < dV - 1e-9
            if np.any(ref_m):
                lo_s, hi_s = 0.5, 1.0
                while True:
                    wK_tr = dK.copy()
                    wK_tr[var_idx] = np.where(ref_m, np.maximum(wV_lb, wV_sol * lo_s), dV)
                    if fast_core_wm(lK, uK, wK_tr, m)[0] <= eps or lo_s < 1e-6:
                        break
                    lo_s *= 0.5
                for _ in range(22):
                    mid_s = 0.5 * (lo_s + hi_s)
                    wK_tr = dK.copy()
                    wK_tr[var_idx] = np.where(ref_m, np.maximum(wV_lb, wV_sol * mid_s), dV)
                    if fast_core_wm(lK, uK, wK_tr, m)[0] <= eps:
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                wK_rep = dK.copy()
                wK_rep[var_idx] = np.where(ref_m, np.maximum(wV_lb, wV_sol * lo_s), dV)
                if fast_core_wm(lK, uK, wK_rep, m)[0] <= eps + 1e-9:
                    c_rep = incremental_work(wK_rep, dK, cK, p)
                    if c_rep < ub_best:
                        ub_best = c_rep
                        wK_best = wK_rep.copy()
                    for q in range(nV):
                        supp_pts[q].append(float(wK_rep[var_idx[q]]))

        if max(0.0, ub_best - lb_global) / max(ub_best, 1e-12) <= gap_tol:
            break

    w_full = d_full.copy()
    w_full[keep_idx] = wK_best
    assert lb_global <= ub_best+1e-5
    assert exact_worst_width(l,u,w_full,m)[0] <= eps+1e-8
    final_lb = min(ub_best, lb_global)
    return {
        "w": w_full, "ub": ub_best, "lb": final_lb,
        "gap_rel": max(0.0, ub_best - final_lb) / max(ub_best, 1e-12),
        "cuts": len(cut_thresholds), "iters": iters_done,
        "core_size": nK, "time_sec": time.perf_counter() - t0
    }


def fptas_anchored_fixed_nu(
    l_act: np.ndarray, u_act: np.ndarray, c_act: np.ndarray,
    t_anchor: float, nu_fixed: float, req_reduction: float, p: float, delta: float = 0.05
) -> Tuple[float, np.ndarray]:
    """Bottleneck-scaled fixed-nu (1 + delta)-FPTAS."""
    n_a = len(l_act)
    d_act = u_act - l_act
    if req_reduction <= 1e-12 or n_a == 0:
        return 0.0, d_act.copy()

    base_low = np.maximum(l_act, t_anchor)
    r_bar = np.maximum(0.0, u_act - np.maximum(l_act, nu_fixed))

    def max_red_given_M(M_cap: float) -> np.ndarray:
        if M_cap <= 0.0:
            return np.zeros(n_a, dtype=float)
        w_min = ((d_act ** (-p)) + M_cap / np.maximum(c_act ** p, 1e-30)) ** (-1.0 / p)
        rem_ex = np.maximum(0.0, base_low + w_min - nu_fixed)
        return np.maximum(0.0, r_bar - rem_ex)

    lo_M, hi_M = 1e-15, 1.0
    while float(np.sum(max_red_given_M(hi_M))) < req_reduction:
        hi_M *= 4.0
    for _ in range(60):
        mid_M = 0.5 * (lo_M + hi_M)
        if float(np.sum(max_red_given_M(mid_M))) >= req_reduction:
            hi_M = mid_M
        else:
            lo_M = mid_M
    M_star = hi_M

    delta_cost = (delta * M_star) / n_a
    B_tot = int(math.ceil((n_a * n_a) / delta)) + n_a

    b_grid = np.arange(B_tot + 1, dtype=float) * delta_cost
    dp = np.full(B_tot + 1, -1e18, dtype=float)
    dp[0] = 0.0
    choice_table = np.zeros((n_a, B_tot + 1), dtype=int)

    for i in range(n_a):
        w_grid = ((d_act[i] ** (-p)) + b_grid / max(float(c_act[i] ** p), 1e-30)) ** (-1.0 / p)
        rem_grid = np.maximum(0.0, base_low[i] + w_grid - nu_fixed)
        red_grid = np.maximum(0.0, r_bar[i] - rem_grid)
        red_grid[0] = 0.0

        new_dp = dp.copy()
        sat_idx = int(np.searchsorted(red_grid, r_bar[i] - 1e-14))
        b_item_max = min(B_tot, sat_idx + 1)
        for b_tot in range(B_tot, -1, -1):
            best_val = dp[b_tot]
            best_bi = 0
            lim_bi = min(b_tot, b_item_max)
            if lim_bi >= 1:
                cand_vals = dp[b_tot - lim_bi:b_tot][::-1] + red_grid[1:lim_bi + 1]
                idx_max = int(np.argmax(cand_vals))
                if cand_vals[idx_max] > best_val:
                    best_val = float(cand_vals[idx_max])
                    best_bi = idx_max + 1
            new_dp[b_tot] = best_val
            choice_table[i, b_tot] = best_bi
        dp = new_dp

    feas_b = np.where(dp >= req_reduction - 1e-11)[0]
    b_star = int(feas_b[0]) if len(feas_b) > 0 else B_tot

    w_out = d_act.copy()
    cur_b = b_star
    for i in range(n_a - 1, -1, -1):
        bi = int(choice_table[i, cur_b])
        if bi > 0:
            spend = bi * delta_cost
            w_out[i] = float(((d_act[i] ** (-p)) + spend / max(float(c_act[i] ** p), 1e-30)) ** (-1.0 / p))
        cur_b -= bi

    return incremental_work(w_out, d_act, c_act, p), w_out


def screened_equal_work_allocation(
    l: np.ndarray, u: np.ndarray, c: np.ndarray, m: int, eps: float, p: float
) -> np.ndarray:
    """Baseline: equal incremental work allocated to every active scenario in A."""
    d = u - l
    keep_idx, lK, uK, cK = compress_active_core(l, u, c, m)
    dK = uK - lK
    if fast_core_wm(lK, uK, dK, m)[0] <= eps + 1e-12:
        return d.copy()
    t_under = float(np.partition(lK, len(lK) - m)[len(lK) - m])
    idx_A = np.where((dK > 1e-14) & (uK > t_under + 1e-13))[0]
    if len(idx_A) == 0:
        return d.copy()

    def width_for_work(work_item: float) -> np.ndarray:
        w = dK.copy()
        w[idx_A] = ((dK[idx_A] ** (-p)) + work_item / np.maximum(cK[idx_A] ** p, 1e-20)) ** (-1.0 / p)
        return w

    lo, hi = 0.0, float(np.max((cK[idx_A] / (0.5 * eps)) ** p)) + 1.0
    while fast_core_wm(lK, uK, width_for_work(hi), m)[0] > eps:
        hi *= 4.0
    for _ in range(46):
        mid = 0.5 * (lo + hi)
        if fast_core_wm(lK, uK, width_for_work(mid), m)[0] <= eps:
            hi = mid
        else:
            lo = mid
    w_full = d.copy()
    w_full[keep_idx] = width_for_work(hi)
    return w_full


# ==============================================================================
# PART 2: SUITE 1 — AUTOMATED THEORY & AUDIT REGRESSION SUITE
# ==============================================================================

def run_suite1_theory_audit(quick: bool, out_dir: str) -> List[Dict]:
    print("\n[Suite 1] Running Theory & Audit Regression Suite ...")
    rng = np.random.default_rng(20261222)
    rows = []

    n_t34 = 500 if quick else 3000
    mismatches_34 = 0
    for _ in range(n_t34):
        N = int(rng.integers(2, 14))
        m = int(rng.integers(1, N + 1))
        l = rng.choice([-3.0, 0.0, 0.0, 2.0, 5.0], size=N)
        d = rng.choice([0.0, 0.0, 1.5, 4.0], size=N)
        u = l + d
        w = np.array([0.0 if d[i] == 0 else rng.uniform(0.05, d[i]) for i in range(N)])
        wm_fast, _ = exact_worst_width(l, u, w, m)
        t_dense = np.unique(np.concatenate([l, u - w, np.linspace(min(l) - 1, max(u) + 1, 150)]))
        wm_dense = max(phi_m_at_t(l, u, w, float(t), m) / m for t in t_dense)
        if abs(wm_fast - wm_dense) > 1e-10:
            mismatches_34 += 1
    rows.append({"check": "Theorem 3.4 (O(N log N) two-tree oracle w/ ties & d_i=0)", "trials": n_t34, "violations": mismatches_34})

    n_l43 = 5000 if quick else 50000
    viol_43 = 0
    for _ in range(n_l43):
        li = rng.uniform(-10, 10)
        di = rng.uniform(0.1, 12)
        ui = li + di
        w1 = rng.uniform(0.0, di)
        w2 = rng.uniform(0.0, w1)
        ts = rng.uniform(-15, 25)
        a1, a2 = min(max(li, ts), ui - w1), min(max(li, ts), ui - w2)
        if a2 < a1 - 1e-12 or (a2 + w2) > (a1 + w1) + 1e-12:
            viol_43 += 1
    rows.append({"check": "Lemma 4.5 (Nested common-threshold oracle)", "trials": n_l43, "violations": viol_43})

    part_instances = [[1, 5, 6], [2, 3, 5, 8], [3, 3, 3, 3], [2, 4, 5, 9], [4, 6, 7, 9], [3, 5, 7, 11]]
    viol_51, viol_a1 = 0, 0
    for a_lst in part_instances:
        a = np.array(a_lst, dtype=float)
        n = len(a)
        S = 0.5 * float(np.sum(a))
        solv = any(abs(sum(a_lst[i] for i in range(n) if (mk >> i) & 1) - S) < 1e-9 for mk in range(1 << n))
        best_K = 1e18
        for mk in range(1 << n):
            R = [i for i in range(n) if (mk >> i) & 1]
            cap_R = 19.0 * S - 11.0 * sum(a[i] for i in range(n) if i not in R)
            if len(R) == 0:
                if cap_R >= -1e-12:
                    best_K = min(best_K, 0.0)
                continue
            if cap_R <= 1e-12:
                continue
            ratio = min(11.0, cap_R / sum(a[i] for i in R))
            K_val = sum(256.0 * (a[i] ** 3) * (1.0 / ((ratio * a[i]) ** 2) - 1.0 / ((16.0 * a[i]) ** 2)) for i in R)
            best_K = min(best_K, K_val)
        if (solv and abs(best_K - 3.0 * S) > 1e-7) or ((not solv) and best_K <= 3.0 * S + 1e-5):
            viol_51 += 1
        c_fptas, _ = fptas_anchored_fixed_nu(-5.0 * a, 11.0 * a, 16.0 * (a ** 1.5), 0.0, 0.0, 3.0 * S, p=2.0, delta=0.05)
        if c_fptas > 1.05 * best_K + 1e-6 or c_fptas < best_K - 1e-6:
            viol_a1 += 1

    eta = 1e-9
    opt_jump = 1.0 / ((1.0 - eta) ** 2) - 0.25
    c_jump, _ = fptas_anchored_fixed_nu(np.array([-1.0]), np.array([1.0]), np.array([1.0]), 0.0, 0.0, eta, p=2.0, delta=0.05)
    if c_jump > 1.05 * opt_jump + 1e-6 or c_jump < opt_jump - 1e-6:
        viol_a1 += 1
    rows.append({"check": "Theorem 5.1 (Exact Partition tangency reduction)", "trials": len(part_instances), "violations": viol_51})
    rows.append({"check": "Proposition 6.6 (Bottleneck FPTAS on Partition & jump)", "trials": len(part_instances) + 1, "violations": viol_a1})

    n_lt_chk = 20 if quick else 50
    viol_lt = 0
    for _ in range(n_lt_chk):
        l = rng.choice([-2.0, 0.0, 2.0, 3.5, 3.5], size=3)
        d = rng.choice([0.0, 1.5, 4.0, 6.0], size=3)
        u = l + d
        c = rng.uniform(0.5, 3.5, size=3)
        m_t = int(rng.integers(1, 4))
        iw, _ = exact_worst_width(l, u, d, m_t)
        if iw <= 0.15:
            continue
        eps = round(float(rng.uniform(0.25, 0.75) * iw), 3)
        res_lt = solve_lt_mioa(l, u, c, m_t, eps, p=2.0, max_iters=12, gap_tol=1e-3)
        if exact_worst_width(l, u, res_lt["w"], m_t)[0] > eps + 1e-6:
            viol_lt += 1
    rows.append({"check": "LT-MIOA (Exact active-core MILP outer-approximation)", "trials": n_lt_chk, "violations": viol_lt})

    csv_path = os.path.join(out_dir, "suite1_theory_audit.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["check", "trials", "violations"])
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"  - {r['check']}: {r['trials']} trials, {r['violations']} violations")
    assert sum(r["violations"] for r in rows) == 0, "Suite 1 Audit failed!"
    return rows


# ==============================================================================
# PART 3: SUITE 2 & SUITE 4 — BARRIER PDE BOOK + 9-CONFIG SENSITIVITY SWEEP
# ==============================================================================

def bs_dao_put_exact(S0: float, K: float, B: float, T: float, r: float, sigma: float) -> float:
    if S0 <= B or K <= B:
        return 0.0
    sqT = sigma * math.sqrt(T)
    lam = (r - 0.5 * sigma * sigma) / (sigma * sigma)

    def phi_band(S: float) -> float:
        d1_k = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / sqT
        d2_k = d1_k - sqT
        d1_b = (math.log(S / B) + (r + 0.5 * sigma * sigma) * T) / sqT
        d2_b = d1_b - sqT
        prob_band = norm.cdf(d2_b) - norm.cdf(d2_k)
        exp_S_band = S * math.exp(r * T) * (norm.cdf(d1_b) - norm.cdf(d1_k))
        return math.exp(-r * T) * (K * prob_band - exp_S_band)

    return max(0.0, float(phi_band(S0) - ((B / S0) ** (2.0 * lam)) * phi_band((B * B) / S0)))


def crank_nicolson_dao_put(S0: float, K: float, B: float, T: float, r: float, sigma: float, M_x: int) -> Tuple[float, int]:
    if S0 <= B or K <= B:
        return 0.0, 0
    x0 = math.log(S0 / B)
    x_k = math.log(K / B)
    x_max = max(x0, x_k) + 4.5 * sigma * math.sqrt(T)
    j_k = max(4, int(round(M_x * x_k / x_max)))
    dx = x_k / j_k
    x_max = M_x * dx
    M_t = M_x
    dt = T / M_t

    x = np.linspace(0.0, x_max, M_x + 1)
    S_grid = B * np.exp(x)
    V_cur = np.maximum(K - S_grid, 0.0)
    V_cur[0] = 0.0

    mu = r - 0.5 * sigma * sigma
    sig2 = sigma * sigma
    n_int = M_x - 1

    def implicit_quarter_step(dt_s: float):
        nonlocal V_cur
        alpha = 0.5 * dt_s * (sig2 / (dx * dx) - mu / dx)
        beta = -dt_s * (sig2 / (dx * dx) + r)
        gamma = 0.5 * dt_s * (sig2 / (dx * dx) + mu / dx)
        rhs = V_cur[1:M_x].copy()
        a_sub, b_diag, c_sup = -alpha, 1.0 - beta, -gamma
        cp = np.empty(n_int)
        dp = np.empty(n_int)
        cp[0] = c_sup / b_diag
        dp[0] = rhs[0] / b_diag
        for k in range(1, n_int):
            inv_d = 1.0 / (b_diag - a_sub * cp[k - 1])
            cp[k] = c_sup * inv_d
            dp[k] = (rhs[k] - a_sub * dp[k - 1]) * inv_d
        V_nxt = np.zeros(M_x + 1)
        V_nxt[M_x - 1] = dp[n_int - 1]
        for k in range(n_int - 2, -1, -1):
            V_nxt[k + 1] = dp[k] - cp[k] * V_nxt[k + 2]
        V_cur = V_nxt

    for _ in range(4):
        implicit_quarter_step(0.25 * dt)

    alpha = 0.5 * dt * (sig2 / (dx * dx) - mu / dx)
    beta = -dt * (sig2 / (dx * dx) + r)
    gamma = 0.5 * dt * (sig2 / (dx * dx) + mu / dx)
    a_sub, b_diag, c_sup = -0.5 * alpha, 1.0 - 0.5 * beta, -0.5 * gamma

    cp_cn = np.empty(n_int)
    inv_d = np.empty(n_int)
    inv_d[0] = 1.0 / b_diag
    cp_cn[0] = c_sup * inv_d[0]
    for k in range(1, n_int):
        inv_d[k] = 1.0 / (b_diag - a_sub * cp_cn[k - 1])
        cp_cn[k] = c_sup * inv_d[k]

    for _ in range(1, M_t):
        rhs = V_cur[1:M_x] + 0.5 * (alpha * V_cur[0:M_x - 1] + beta * V_cur[1:M_x] + gamma * V_cur[2:M_x + 1])
        dp = np.empty(n_int)
        dp[0] = rhs[0] * inv_d[0]
        for k in range(1, n_int):
            dp[k] = (rhs[k] - a_sub * dp[k - 1]) * inv_d[k]
        V_nxt = np.zeros(M_x + 1)
        V_nxt[M_x - 1] = dp[n_int - 1]
        for k in range(n_int - 2, -1, -1):
            V_nxt[k + 1] = dp[k] - cp_cn[k] * V_nxt[k + 2]
        V_cur = V_nxt

    idx0 = min(max(1, int(x0 / dx)), M_x - 1)
    xl = x[idx0 - 1:idx0 + 2]
    vl = V_cur[idx0 - 1:idx0 + 2]
    L0 = ((x0 - xl[1]) * (x0 - xl[2])) / ((xl[0] - xl[1]) * (xl[0] - xl[2]))
    L1 = ((x0 - xl[0]) * (x0 - xl[2])) / ((xl[1] - xl[0]) * (xl[1] - xl[2]))
    L2 = ((x0 - xl[0]) * (x0 - xl[1])) / ((xl[2] - xl[0]) * (xl[2] - xl[1]))
    return max(0.0, float(L0 * vl[0] + L1 * vl[1] + L2 * vl[2])), M_x * M_t


DYADIC_LADDER = [24, 48, 96, 192, 384, 768, 1536]


def _pde_pilot_dyadic(args) -> Tuple[int, float, float, float, float, int, bool, Dict[int, float]]:
    i, notional, base_val, S_s, K, B, T, r_s, sig_s, safety = args
    true_loss = notional * bs_dao_put_exact(S_s, K, B, T, r_s, sig_s) - base_val
    if S_s <= B:
        return i, -base_val, -base_val, -base_val, 0.0, 0, True, {}

    p24, ops24 = crank_nicolson_dao_put(S_s, K, B, T, r_s, sig_s, M_x=24)
    p48, ops48 = crank_nicolson_dao_put(S_s, K, B, T, r_s, sig_s, M_x=48)
    v24, v48 = notional * p24, notional * p48
    v_rich = (4.0 * v48 - v24) / 3.0
    prox = max(1.0, 0.08 / max(math.log(S_s / B), 0.008))
    half_w = safety * abs(v48 - v24) / 3.0 + 0.035 * prox
    loss_mid = v_rich - base_val
    li, ui = loss_mid - half_w, loss_mid + half_w
    contained = (li - 1e-9 <= true_loss <= ui + 1e-9)
    di = ui - li
    ci = di * float(ops24 + ops48)
    return i, true_loss, li, ui, ci, ops24 + ops48, contained, {24: v24, 48: v48}


def _pde_refine_dyadic(args) -> Tuple[int, float, float, int, bool, Dict[int, float]]:
    i, notional, base_val, S_s, K, B, T, r_s, sig_s, l_prev, u_prev, w_target, safety, cache_i = args
    d_prev = u_prev - l_prev
    true_loss = notional * bs_dao_put_exact(S_s, K, B, T, r_s, sig_s) - base_val
    loc_cache = dict(cache_i)
    if w_target >= d_prev - 1e-12 or d_prev <= 1e-14 or S_s <= B:
        return i, l_prev, u_prev, 0, (l_prev - 1e-9 <= true_loss <= u_prev + 1e-9), loc_cache

    nl, nu = l_prev, u_prev
    new_ops = 0
    prox_base = max(1.0, 0.08 / max(math.log(S_s / B), 0.008))

    for q_idx in range(2, len(DYADIC_LADDER)):
        M_f = DYADIC_LADDER[q_idx]
        M_h = DYADIC_LADDER[q_idx - 1]
        if M_h not in loc_cache:
            ph, oh = crank_nicolson_dao_put(S_s, K, B, T, r_s, sig_s, M_x=M_h)
            loc_cache[M_h] = notional * ph
            new_ops += oh
        if M_f not in loc_cache:
            pf, of = crank_nicolson_dao_put(S_s, K, B, T, r_s, sig_s, M_x=M_f)
            loc_cache[M_f] = notional * pf
            new_ops += of

        vh, vf = loc_cache[M_h], loc_cache[M_f]
        v_rich = (4.0 * vf - vh) / 3.0
        prox_q = prox_base * ((48.0 / M_f) ** 2)
        half_w = safety * abs(vf - vh) / 3.0 + 0.035 * prox_q
        loss_mid = v_rich - base_val
        nl = max(nl, loss_mid - half_w)
        nu = min(nu, loss_mid + half_w)
        if nu - nl <= w_target + 1e-12:
            break

    return i, nl, nu, new_ops, (nl - 1e-9 <= true_loss <= nu + 1e-9), loc_cache


def run_suite2_and_suite4_pde(N: int, m: int, workers: int, quick: bool, out_dir: str) -> Tuple[List[Dict], Dict, List[Dict]]:
    print(f"\n[Suite 2] Engine A: Dyadic-Cached Short Down-and-Out Put PDE Book (N={N}, m={m}, p=1) ...")
    t0 = time.perf_counter()
    rng = np.random.default_rng(202609)

    notional = 10.0
    S0, K, B, T, r0, sig0 = 100.0, 114.0, 80.0, 0.5, 0.035, 0.24
    base_val = notional * bs_dao_put_exact(S0, K, B, T, r0, sig0)

    z_sp = rng.standard_t(df=5, size=N)
    S_shocks = S0 * np.exp(-0.04 + 0.085 * z_sp)
    sig_shocks = np.clip(sig0 * np.exp(0.20 * rng.standard_normal(N)), 0.11, 0.58)
    r_shocks = np.clip(r0 + 0.008 * rng.standard_normal(N), 0.0, 0.08)

    safety = 6.0
    p_args = [
        (i, notional, base_val, float(S_shocks[i]), K, B, T, float(r_shocks[i]), float(sig_shocks[i]), safety)
        for i in range(N)
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            pres = list(ex.map(_pde_pilot_dyadic, p_args, chunksize=max(1, N // (workers * 4))))
    else:
        pres = [_pde_pilot_dyadic(a) for a in p_args]

    true_losses = np.array([x[1] for x in pres])
    l0 = np.array([x[2] for x in pres])
    u0 = np.array([x[3] for x in pres])
    c_vec = np.array([x[4] for x in pres])
    pilot_caches = [x[7] for x in pres]
    d0 = u0 - l0

    true_es = tail_m(true_losses, m) / m
    init_wm, _ = exact_worst_width(l0, u0, d0, m)
    eps = round(0.18 * init_wm, 4)

    t_under = float(np.partition(l0, N - m)[N - m])
    n_active = int(np.sum((d0 > 1e-12) & (u0 > t_under + 1e-12)))
    print(f"  Pilot complete in {time.perf_counter()-t0:.2f}s | True ES_m = {true_es:.4f} | Initial W_m = {init_wm:.4f} -> Target eps = {eps:.4f}")

    def check(label,L,U):
        good=(L<=true_losses+1e-9)&(U>=true_losses-1e-9)
        cutoff=np.sort(L[good])[-m]
        omitted=np.maximum(true_losses,U)[~good]
        print("CHECK",label,"misses",np.sum(~good),"empty",np.sum(L>U),"verified cutoff",cutoff,"largest omitted",np.max(omitted,initial=-np.inf),"IDs",np.where(~good)[0])
        assert np.all(omitted<=cutoff)
    check("pilot",l0,u0)
    def execute_static_plan(name: str, w_plan: np.ndarray, alloc_sec: float, extra_info: Dict = None) -> Dict:
        t_e = time.perf_counter()
        ref_tasks = [
            (i, notional, base_val, float(S_shocks[i]), K, B, T, float(r_shocks[i]), float(sig_shocks[i]),
             float(l0[i]), float(u0[i]), float(w_plan[i]), safety, pilot_caches[i])
            for i in range(N) if w_plan[i] < d0[i] - 1e-11 and d0[i] > 1e-12
        ]
        if workers > 1 and len(ref_tasks) > 0:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                rres = list(ex.map(_pde_refine_dyadic, ref_tasks, chunksize=max(1, len(ref_tasks) // (workers * 2) + 1)))
        else:
            rres = [_pde_refine_dyadic(a) for a in ref_tasks]

        l_fin, u_fin = l0.copy(), u0.copy()
        actual_ops = 0
        ref_valid_cnt = 0
        for i, nl, nu, ops_i, cf, _ in rres:
            l_fin[i], u_fin[i] = nl, nu
            actual_ops += ops_i
            ref_valid_cnt += int(cf)

        check(name,l_fin,u_fin)
        d_realized = u_fin - l_fin
        es_lo, es_hi = tail_m(l_fin, m) / m, tail_m(u_fin, m) / m
        wm_actual_static, _ = exact_worst_width(l0, u0, d_realized, m)
        row = {
            "policy": name,
            "scenarios_refined": len(ref_tasks),
            "refined_brackets_valid": f"{ref_valid_cnt}/{len(ref_tasks)}",
            "model_work": incremental_work(w_plan, d0, c_vec, p=1.0),
            "actual_pde_node_steps": actual_ops,
            "certified_Wm": wm_actual_static,
            "realized_ES_width": max(0.0, es_hi - es_lo),
            "es_covered": int(es_lo - 1e-7 <= true_es <= es_hi + 1e-7),
            "alloc_time_sec": alloc_sec,
            "pde_time_sec": time.perf_counter() - t_e,
        }
        if extra_info:
            row.update(extra_info)
        return row

    results = []

    ta = time.perf_counter()
    w_unif = np.minimum(d0, eps)
    results.append(execute_static_plan("Unscreened Uniform Width", w_unif, time.perf_counter() - ta))

    ta = time.perf_counter()
    w_eq = screened_equal_work_allocation(l0, u0, c_vec, m, eps, p=1.0)
    results.append(execute_static_plan("Screened Equal Compute", w_eq, time.perf_counter() - ta))

    ta = time.perf_counter()
    w_tilde, w_heur = screened_surrogate_with_cap_restoration(l0, u0, c_vec, m, eps, p=1.0)
    t_heur = time.perf_counter() - ta
    n_restored = int(np.sum((w_tilde < d0 - 1e-11) & (w_heur >= d0 - 1e-11)))
    results.append(execute_static_plan("Screened Power-Law + Cap Restore", w_heur, t_heur, {"cap_restored": n_restored}))

    lt_out = solve_lt_mioa(l0, u0, c_vec, m, eps, p=1.0, max_iters=10, gap_tol=5e-4, time_limit_per_iter=120.0)
    w_lt = lt_out["w"]
    results.append(execute_static_plan(
        "Exact Active-Core LT-MIOA (HiGHS)", w_lt, lt_out["time_sec"],
        {"LB_global": lt_out["lb"], "opt_gap_pct": 100.0 * lt_out["gap_rel"], "cuts": lt_out["cuts"]}
    ))

    t_ad = time.perf_counter()
    L_cur, U_cur = l0.copy(), u0.copy()
    w_paid = d0.copy()
    requested=d0.copy()
    ad_caches = [dict(c_d) for c_d in pilot_caches]
    eps_sched = [2.4 * eps, 1.4 * eps, eps]
    total_ad_ops = 0
    total_ad_alloc_sec = 0.0
    refined_ever = {}
    batches_used = 0

    for b_idx, eps_r in enumerate(eps_sched):
        if (tail_m(U_cur, m) - tail_m(L_cur, m)) / m <= eps + 1e-12:
            break
        batches_used += 1
        ta_b = time.perf_counter()
        d_cur = U_cur - L_cur
        _, w_prov = screened_surrogate_with_cap_restoration(L_cur, U_cur, c_vec, m, eps_r, p=1.0)
        if b_idx < len(eps_sched) - 1:
            w_batch = np.minimum(d_cur, np.maximum(w_prov, w_lt))
        else:
            w_planA = np.minimum(d_cur, w_lt)
            w_planB = np.minimum(d_cur, w_prov)
            remA = incremental_work(np.minimum(w_paid, w_planA), w_paid, c_vec, p=1.0)
            remB = incremental_work(np.minimum(w_paid, w_planB), w_paid, c_vec, p=1.0)
            def extra(w):
                query=np.where(w<d_cur-1e-11,w,requested)
                return incremental_work(np.minimum(requested,query),requested,c_vec,1.)
            print("FINAL COMPARISON realized",remA,remB,"requested",extra(w_planA),extra(w_planB))
            w_batch = w_planB if extra(w_planB) <= extra(w_planA) else w_planA
        total_ad_alloc_sec += (time.perf_counter() - ta_b)

        tasks_b = [
            (i, notional, base_val, float(S_shocks[i]), K, B, T, float(r_shocks[i]), float(sig_shocks[i]),
             float(L_cur[i]), float(U_cur[i]), float(w_batch[i]), safety, ad_caches[i])
            for i in range(N) if d_cur[i] > 1e-12 and w_batch[i] < d_cur[i] - 1e-11
        ]
        if workers > 1 and len(tasks_b) > 0:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                bres = list(ex.map(_pde_refine_dyadic, tasks_b, chunksize=max(1, len(tasks_b) // (workers * 2) + 1)))
        else:
            bres = [_pde_refine_dyadic(a) for a in tasks_b]

        for i, nl, nu, ops_i, cf_i, new_cache_i in bres:
            L_cur[i], U_cur[i] = nl, nu
            ad_caches[i] = new_cache_i
            requested[i]=min(requested[i],w_batch[i])
            w_paid[i] = min(w_paid[i], nu - nl)
            if ops_i > 0:
                refined_ever[i] = cf_i
            total_ad_ops += ops_i

    check("adaptive",L_cur,U_cur)
    print("PAID",incremental_work(requested,d0,c_vec,1.),"static",lt_out["ub"],"LB",lt_out["lb"],"cuts",lt_out["cuts"])
    assert incremental_work(requested,d0,c_vec,1.)<=lt_out['ub']+1e-6
    print("REALIZED WIDTH DIAGNOSTIC",incremental_work(U_cur-L_cur,d0,c_vec,1.))
    np.savez(os.path.join(out_dir,'adaptive.npz'),l=l0,u=u0,c=c_vec,requested=requested,
             reference=w_lt,lower=L_cur,upper=U_cur,loss=true_losses,m=m,eps=eps)
    es_lo_ad, es_hi_ad = tail_m(L_cur, m) / m, tail_m(U_cur, m) / m
    ad_valid_cnt = sum(1 for v in refined_ever.values() if v)
    results.append({
        "policy": f"Adaptive Multi-Batch (Alg. 1, R={batches_used})",
        "scenarios_refined": len(refined_ever),
        "refined_brackets_valid": f"{ad_valid_cnt}/{len(refined_ever)}",
        "model_work": incremental_work(requested, d0, c_vec, p=1.0),
        "actual_pde_node_steps": total_ad_ops,
        "certified_Wm": max(0.0, es_hi_ad - es_lo_ad),
        "realized_ES_width": max(0.0, es_hi_ad - es_lo_ad),
        "es_covered": int(es_lo_ad - 1e-7 <= true_es <= es_hi_ad + 1e-7),
        "alloc_time_sec": total_ad_alloc_sec,
        "pde_time_sec": time.perf_counter() - t_ad - total_ad_alloc_sec,
    })

    lt_steps = max(1, results[3]["actual_pde_node_steps"])
    for r in results:
        r["rel_pde_steps_vs_lt"] = r["actual_pde_node_steps"] / lt_steps
        print(f"  * {r['policy']:38s} | ref={r['scenarios_refined']:4d} ({r['refined_brackets_valid']:9s}) | PDE steps={r['actual_pde_node_steps']:11,d} ({r['rel_pde_steps_vs_lt']:5.2f}x) | model={r['model_work']:10,.1f} | ES cov={r['es_covered']}")

    csv_path = os.path.join(out_dir, "suite2_pde_barrier_frtb.csv")
    keys = ["policy", "scenarios_refined", "refined_brackets_valid", "model_work", "actual_pde_node_steps",
            "rel_pde_steps_vs_lt", "certified_Wm", "realized_ES_width", "es_covered", "alloc_time_sec", "pde_time_sec"]
    with open(csv_path, "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w_csv.writeheader()
        w_csv.writerows(results)

    print(f"\n[Suite 4] Running 9-Configuration Multi-Parameter Sensitivity Grid (N={N}) ...")
    m_small = max(3, N // 100)
    m_mid = m
    m_large = min(N - 1, max(m + 2, N // 20))
    configs = [
        (m_small, 0.18, 1.0),
        (m_mid,   0.18, 1.0),
        (m_large, 0.18, 1.0),
        (m_mid,   0.10, 1.0),
        (m_mid,   0.30, 1.0),
        (m_mid,   0.18, 1.5),
        (m_mid,   0.18, 2.0),
        (m_small, 0.10, 2.0),
        (m_large, 0.30, 1.5),
    ]
    sweep_rows = []
    for m_sw, eps_rat, p_sw in configs:
        keep_idx, lK0, uK0, _ = compress_active_core(l0, u0, c_vec, m_sw)
        iw_m, _ = fast_core_wm(lK0, uK0, uK0 - lK0, m_sw)
        eps_sw = round(eps_rat * iw_m, 4)
        c_sw = np.where(d0 > 1e-12, d0 * (2880.0 ** (1.0 / p_sw)), 0.0)
        cK_sw = c_sw[keep_idx]

        work_unif = incremental_work(np.minimum(d0, eps_sw), d0, c_sw, p_sw)
        w_eq_sw = screened_equal_work_allocation(l0, u0, c_sw, m_sw, eps_sw, p_sw)
        work_eq = incremental_work(w_eq_sw, d0, c_sw, p_sw)

        t_h0 = time.perf_counter()
        w_til_s, w_hr_s = screened_surrogate_with_cap_restoration(lK0, uK0, cK_sw, m_sw, eps_sw, p_sw)
        ms_hr = 1000.0 * (time.perf_counter() - t_h0)
        work_hr = incremental_work(w_hr_s, uK0 - lK0, cK_sw, p_sw)
        n_rest = int(np.sum((w_til_s < (uK0 - lK0) - 1e-11) & (w_hr_s >= (uK0 - lK0) - 1e-11)))

        lt_sw = solve_lt_mioa(l0, u0, c_sw, m_sw, eps_sw, p=p_sw, max_iters=8, gap_tol=1e-3, time_limit_per_iter=120.0)
        work_lt = lt_sw["ub"]
        heur_ex = 100.0 * max(0.0, work_hr - work_lt) / max(work_lt, 1e-12)
        lt_gap = 100.0 * lt_sw["gap_rel"]
        row_s = {
            "m": m_sw,
            "alpha_pct": round(100.0 * (1.0 - m_sw / N), 1),
            "eps_ratio": eps_rat,
            "p": p_sw,
            "core_K": lt_sw["core_size"],
            "cap_restored": n_rest,
            "unif_x": round(work_unif / max(work_lt, 1e-12), 1),
            "eq_x": round(work_eq / max(work_lt, 1e-12), 2),
            "heur_excess_pct": round(heur_ex, 2),
            "lt_gap_pct": round(lt_gap, 3),
            "cuts": lt_sw["cuts"],
            "heur_ms": round(ms_hr, 2),
            "lt_sec": round(lt_sw["time_sec"], 2),
        }
        sweep_rows.append(row_s)
        print(f"  * m={m_sw:3d} ({row_s['alpha_pct']:4.1f}%), eps/W0={eps_rat:.2f}, p={p_sw:.1f} | |K|={row_s['core_K']:3d} | Unif={row_s['unif_x']:6.1f}x, Eq={row_s['eq_x']:4.2f}x | Heur+{row_s['heur_excess_pct']:5.2f}% | LT-MIOA gap={row_s['lt_gap_pct']:5.3f}% ({row_s['lt_sec']:.2f}s)")

    sw_csv = os.path.join(out_dir, "suite4_sensitivity_grid.csv")
    with open(sw_csv, "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(sweep_rows)

    meta = {"N": N, "m": m, "true_es": true_es, "init_wm": init_wm, "eps": eps,
            "n_active": n_active, "lb_global": results[3].get("LB_global", 0.0),
            "opt_gap_pct": results[3].get("opt_gap_pct", 0.0), "cuts": results[3].get("cuts", 1),
            "cap_restored": results[2].get("cap_restored", 0)}
    return results, meta, sweep_rows


# ==============================================================================
# PART 4: SUITE 3 — ENGINE B: GEOMETRIC-GRID EMPIRICAL-BERNSTEIN & ACTIVE NEYMAN
# ==============================================================================

def bs_put_exact_vec(S: np.ndarray, K: float, T: float, r: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sqT = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / sqT
    d2 = d1 - sqT
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def build_geometric_grid(k_pilot: int, gamma: float = 1.5, n_rungs: int = 21) -> np.ndarray:
    """
    Deterministic sample-size ladder G = {ceil(k_pilot * gamma^q) : q = 0 .. n_rungs-1}.
    Every queried cumulative sample size in Empirical-Bernstein policies is snapped to G,
    so the finite union bound over [N] x G holds simultaneously for arbitrary data-dependent
    stopping times on the same persistent CRN stream.
    """
    rungs = sorted(set(int(math.ceil(k_pilot * (gamma ** q))) for q in range(n_rungs)))
    return np.array(rungs, dtype=int)


def snap_to_grid(k_raw: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Round each requested sample size up to the smallest rung in `grid` >= k_raw."""
    idx = np.searchsorted(grid, k_raw, side="left")
    idx = np.clip(idx, 0, len(grid) - 1)
    return grid[idx]


def eb_half_width(sample_std: np.ndarray, k_cnt: np.ndarray, B_span: np.ndarray, L_eb: float) -> np.ndarray:
    k_f = np.maximum(k_cnt.astype(float), 2.0)
    return sample_std * np.sqrt(2.0 * L_eb / k_f) + (7.0 * B_span * L_eb) / (3.0 * (k_f - 1.0))


def eb_required_k_on_grid(
    sample_std: np.ndarray, B_span: np.ndarray, target_full_w: np.ndarray, L_eb: float, grid: np.ndarray
) -> np.ndarray:
    """Closed-form Empirical-Bernstein sample-size inversion snapped up to deterministic grid G."""
    w = np.maximum(target_full_w, 1e-7)
    a_coef = 2.0 * sample_std * math.sqrt(2.0 * L_eb)
    c_coef = (14.0 / 3.0) * B_span * L_eb
    u_root = (a_coef + np.sqrt(a_coef * a_coef + 4.0 * w * c_coef)) / (2.0 * w)
    k_req = np.ceil(u_root * u_root + 1.0).astype(int)
    return snap_to_grid(np.maximum(k_req, int(grid[0])), grid)


def run_suite3_crn_mc(N: int, m: int, n_reps: int, use_gpu: bool, out_dir: str) -> Tuple[List[Dict], Dict]:
    dev_str = f"CUDA ({TORCH_DEVICE_NAME})" if (use_gpu and HAS_TORCH_CUDA) else "CPU Vectorized"
    print(f"\n[Suite 3] Engine B: Bounded Short-Put Stress Book + Geometric-Grid EB under CRN (N={N}, m={m}, reps={n_reps}, p=2) on {dev_str} ...")
    rng = np.random.default_rng(202610)

    # Short put book: strike 40, spot 44, maturity 0.5.
    K_put, T_mat, S0_base, r_base, sig_base = 40.0, 0.5, 44.0, 0.03, 0.22
    base_put = float(bs_put_exact_vec(np.array([S0_base]), K_put, T_mat, np.array([r_base]), np.array([sig_base]))[0])

    S_shocks = S0_base * np.exp(-0.04 + 0.22 * rng.standard_normal(N))
    sig_shocks = np.clip(sig_base * np.exp(0.32 * rng.standard_normal(N)), 0.10, 0.70)
    r_shocks = np.clip(r_base + 0.008 * rng.standard_normal(N), 0.0, 0.08)

    B_span = K_put * np.exp(-r_shocks * T_mat)
    Y_true = bs_put_exact_vec(S_shocks, K_put, T_mat, r_shocks, sig_shocks) - base_put
    true_es = tail_m(Y_true, m) / m

    alpha_fail = 0.01
    k_pilot = 64
    k_grid = build_geometric_grid(k_pilot=k_pilot, gamma=1.5, n_rungs=21)  # 64 .. 212,817 (|G| = 21)
    n_grid = len(k_grid)
    L_eb = math.log(4.0 * n_grid * N / alpha_fail)  # union bound over [N] x G

    rho_crn = math.sqrt(0.85)
    idio_crn = math.sqrt(1.0 - 0.85)
    eps_target = 0.35
    z_clt = norm.ppf(1.0 - 0.5 * alpha_fail)

    drift_vec = (r_shocks - 0.5 * sig_shocks * sig_shocks) * T_mat
    vol_sqT = sig_shocks * math.sqrt(T_mat)
    disc_vec = np.exp(-r_shocks * T_mat)

    policy_names = [
        "Buffered Neyman Two-Stage (CRN)",
        "Buffered Neyman Two-Stage (Indep)",
        "Unscreened Uniform EB Width (CRN)",
        "Screened Power-Law + Cap Restore (CRN)",
        "Adaptive Multi-Batch Alg. 1 (CRN)",
    ]
    stats = {name: {"paths": [], "stage2_paths": [], "covered": [], "width": []} for name in policy_names}

    class _PersistentOptionSimulator:
        def __init__(self, crn: bool, rep_seed: int):
            self.crn = crn
            self.rng = np.random.default_rng(rep_seed)
            self.xi_stream = np.empty(0, dtype=float)
            self.k_cur = np.zeros(N, dtype=int)
            self.sum1 = np.zeros(N, dtype=float)
            self.sum2 = np.zeros(N, dtype=float)

        def _ensure_xi(self, k_needed: int):
            if self.crn and k_needed > len(self.xi_stream):
                extra = max(k_needed - len(self.xi_stream), 32768)
                self.xi_stream = np.concatenate([self.xi_stream, self.rng.standard_normal(extra)])

        def advance_to(self, k_target: np.ndarray):
            upd_idx = np.where(k_target > self.k_cur)[0]
            if len(upd_idx) == 0:
                return
            k_max_need = int(np.max(k_target[upd_idx]))
            self._ensure_xi(k_max_need)

            if use_gpu and HAS_TORCH_CUDA:
                xi_t = torch.as_tensor(self.xi_stream[:k_max_need], device="cuda", dtype=torch.float64) if self.crn else None
                g_cuda = torch.Generator(device="cuda")
                g_cuda.manual_seed(int(self.rng.integers(1, 2**31 - 1)))
                # Group scenarios by identical (k0, k1) pairs (k_target takes few distinct values on G)
                k0_all = self.k_cur[upd_idx]
                k1_all = k_target[upd_idx]
                pairs = {}
                for pos_u, sc_i in enumerate(upd_idx):
                    key = (int(k0_all[pos_u]), int(k1_all[pos_u]))
                    pairs.setdefault(key, []).append(int(sc_i))
                for (k0_p, k1_p), sc_list in pairs.items():
                    m_cnt = k1_p - k0_p
                    # Chunk scenarios so B_sub * m_cnt <= 16,000,000 floats on GPU
                    chunk_sz = max(1, min(len(sc_list), 16000000 // max(m_cnt, 1)))
                    for cs in range(0, len(sc_list), chunk_sz):
                        sub = np.array(sc_list[cs:cs + chunk_sz], dtype=int)
                        eta_t = torch.empty((len(sub), m_cnt), device="cuda", dtype=torch.float64).normal_(generator=g_cuda)
                        z_tot = (rho_crn * xi_t[None, k0_p:k1_p] + idio_crn * eta_t) if self.crn else eta_t
                        S_t = torch.as_tensor(S_shocks[sub], device="cuda", dtype=torch.float64)[:, None]
                        dr_t = torch.as_tensor(drift_vec[sub], device="cuda", dtype=torch.float64)[:, None]
                        vs_t = torch.as_tensor(vol_sqT[sub], device="cuda", dtype=torch.float64)[:, None]
                        dc_t = torch.as_tensor(disc_vec[sub], device="cuda", dtype=torch.float64)[:, None]
                        ST = S_t * torch.exp(dr_t + vs_t * z_tot)
                        pay = dc_t * torch.clamp(K_put - ST, min=0.0) - base_put
                        self.sum1[sub] += torch.sum(pay, dim=1).cpu().numpy()
                        self.sum2[sub] += torch.sum(pay * pay, dim=1).cpu().numpy()
                        self.k_cur[sub] = k1_p
            else:
                k0_all = self.k_cur[upd_idx]
                k1_all = k_target[upd_idx]
                pairs = {}
                for pos_u, sc_i in enumerate(upd_idx):
                    key = (int(k0_all[pos_u]), int(k1_all[pos_u]))
                    pairs.setdefault(key, []).append(int(sc_i))
                for (k0_p, k1_p), sc_list in pairs.items():
                    m_cnt = k1_p - k0_p
                    chunk_sz = max(1, min(len(sc_list), 4000000 // max(m_cnt, 1)))
                    for cs in range(0, len(sc_list), chunk_sz):
                        sub = np.array(sc_list[cs:cs + chunk_sz], dtype=int)
                        eta_mat = self.rng.standard_normal((len(sub), m_cnt))
                        z_mat = (rho_crn * self.xi_stream[None, k0_p:k1_p] + idio_crn * eta_mat) if self.crn else eta_mat
                        ST = S_shocks[sub, None] * np.exp(drift_vec[sub, None] + vol_sqT[sub, None] * z_mat)
                        pay = disc_vec[sub, None] * np.maximum(K_put - ST, 0.0) - base_put
                        self.sum1[sub] += np.sum(pay, axis=1)
                        self.sum2[sub] += np.sum(pay * pay, axis=1)
                        self.k_cur[sub] = k1_p

        def mean_and_std(self) -> Tuple[np.ndarray, np.ndarray]:
            k_f = np.maximum(self.k_cur.astype(float), 1.0)
            mu_hat = self.sum1 / k_f
            var_num = np.maximum(0.0, self.sum2 - k_f * (mu_hat * mu_hat))
            return mu_hat, np.sqrt(var_num / np.maximum(k_f - 1.0, 1.0))

    print(f"  Pilot k_0 = {k_pilot} ({N * k_pilot:,d} pilot paths) | Grid |G| = {n_grid} rungs [{k_grid[0]} .. {k_grid[-1]:,d}] | L_EB = {L_eb:.3f} | Target eps = {eps_target:.2f}")
    t_mc = time.perf_counter()
    pilot_total = N * k_pilot

    for rep in range(n_reps):
        seed_crn, seed_ind = 700000 + rep * 37, 800000 + rep * 37
        target_v = ((m * eps_target) / (2.0 * z_clt)) ** 2

        # 2. Buffered Neyman Two-Stage (Independent inner paths)
        sim_ind = _PersistentOptionSimulator(crn=False, rep_seed=seed_ind)
        sim_ind.advance_to(np.full(N, k_pilot, dtype=int))
        mu0_ind, s0_ind = sim_ind.mean_and_std()
        lcb0_ind = mu0_ind - 3.2 * s0_ind / math.sqrt(k_pilot)
        ucb0_ind = mu0_ind + 3.2 * s0_ind / math.sqrt(k_pilot)
        buf_ind = np.where(ucb0_ind >= float(np.partition(lcb0_ind, N - m)[N - m]))[0]
        k_ney_ind = sim_ind.k_cur.copy()
        k_ney_ind[buf_ind] = np.maximum(k_pilot, np.ceil(np.maximum(s0_ind[buf_ind], 0.05) * tail_m(s0_ind[buf_ind], min(m, len(buf_ind))) / target_v).astype(int))
        sim_ind.advance_to(k_ney_ind)
        mu2_ind, s2_ind = sim_ind.mean_and_std()
        top_ind = np.argsort(mu2_ind)[-m:]
        es_ind = float(np.mean(mu2_ind[top_ind]))
        se_ind = math.sqrt(float(np.sum((s2_ind[top_ind] ** 2) / sim_ind.k_cur[top_ind]))) / m
        tot_p_ind = int(np.sum(sim_ind.k_cur))
        stats["Buffered Neyman Two-Stage (Indep)"]["paths"].append(tot_p_ind)
        stats["Buffered Neyman Two-Stage (Indep)"]["stage2_paths"].append(tot_p_ind - pilot_total)
        stats["Buffered Neyman Two-Stage (Indep)"]["covered"].append(int(es_ind - z_clt * se_ind <= true_es <= es_ind + z_clt * se_ind))
        stats["Buffered Neyman Two-Stage (Indep)"]["width"].append(2.0 * z_clt * se_ind)

        def make_crn_pilot():
            s_c = _PersistentOptionSimulator(crn=True, rep_seed=seed_crn)
            s_c.advance_to(np.full(N, k_pilot, dtype=int))
            return s_c

        # 1. Buffered Neyman Two-Stage (CRN inner paths)
        sim_ney_crn = make_crn_pilot()
        mu0_c, s0_c = sim_ney_crn.mean_and_std()
        lcb0_c = mu0_c - 3.2 * s0_c / math.sqrt(k_pilot)
        ucb0_c = mu0_c + 3.2 * s0_c / math.sqrt(k_pilot)
        buf_c = np.where(ucb0_c >= float(np.partition(lcb0_c, N - m)[N - m]))[0]
        k_ney_c = sim_ney_crn.k_cur.copy()
        k_ney_c[buf_c] = np.maximum(k_pilot, np.ceil(np.maximum(s0_c[buf_c], 0.05) * tail_m(s0_c[buf_c], min(m, len(buf_c))) / target_v).astype(int))
        sim_ney_crn.advance_to(k_ney_c)
        mu2_c, s2_c = sim_ney_crn.mean_and_std()
        top_c = np.argsort(mu2_c)[-m:]
        es_c = float(np.mean(mu2_c[top_c]))
        se_c = math.sqrt(float(np.sum((s2_c[top_c] ** 2) / sim_ney_crn.k_cur[top_c]))) / m
        tot_p_crn = int(np.sum(sim_ney_crn.k_cur))
        stats["Buffered Neyman Two-Stage (CRN)"]["paths"].append(tot_p_crn)
        stats["Buffered Neyman Two-Stage (CRN)"]["stage2_paths"].append(tot_p_crn - pilot_total)
        stats["Buffered Neyman Two-Stage (CRN)"]["covered"].append(int(es_c - z_clt * se_c <= true_es <= es_c + z_clt * se_c))
        stats["Buffered Neyman Two-Stage (CRN)"]["width"].append(2.0 * z_clt * se_c)

        # Pilot Empirical-Bernstein brackets at rung 0 (k_pilot in G)
        hw0 = eb_half_width(s0_c, np.full(N, k_pilot, dtype=int), B_span, L_eb)
        l_p, u_p = mu0_c - hw0, mu0_c + hw0
        d_p = u_p - l_p
        c_hat = d_p * math.sqrt(k_pilot)

        # 3. Unscreened Uniform EB Width (snapped to G)
        sim_unif = make_crn_pilot()
        w_unif = np.minimum(d_p, eps_target)
        sim_unif.advance_to(eb_required_k_on_grid(s0_c, B_span, w_unif, L_eb, k_grid))
        mu_u, s_u = sim_unif.mean_and_std()
        hw_u = eb_half_width(s_u, sim_unif.k_cur, B_span, L_eb)
        lu_f, uu_f = np.maximum(l_p, mu_u - hw_u), np.minimum(u_p, mu_u + hw_u)
        while (tail_m(uu_f, m) - tail_m(lu_f, m)) / m > eps_target + 1e-12 and np.any(sim_unif.k_cur < k_grid[-1]):
            k_next_u = eb_required_k_on_grid(s_u, B_span, w_unif, L_eb, k_grid)
            # If rounding kept any violating scenario on same rung, bump one rung in G
            need_bump = (uu_f - lu_f > w_unif + 1e-12) & (k_next_u <= sim_unif.k_cur) & (sim_unif.k_cur < k_grid[-1])
            if np.any(need_bump):
                cur_rungs = np.searchsorted(k_grid, sim_unif.k_cur[need_bump])
                k_next_u[need_bump] = k_grid[np.minimum(cur_rungs + 1, len(k_grid) - 1)]
            if np.all(k_next_u <= sim_unif.k_cur):
                break
            sim_unif.advance_to(np.maximum(sim_unif.k_cur, k_next_u))
            mu_u, s_u = sim_unif.mean_and_std()
            hw_u = eb_half_width(s_u, sim_unif.k_cur, B_span, L_eb)
            lu_f, uu_f = np.maximum(lu_f, mu_u - hw_u), np.minimum(uu_f, mu_u + hw_u)
        es_lo_u, es_hi_u = tail_m(lu_f, m) / m, tail_m(uu_f, m) / m
        tot_u = int(np.sum(sim_unif.k_cur))
        stats["Unscreened Uniform EB Width (CRN)"]["paths"].append(tot_u)
        stats["Unscreened Uniform EB Width (CRN)"]["stage2_paths"].append(tot_u - pilot_total)
        stats["Unscreened Uniform EB Width (CRN)"]["covered"].append(int(es_lo_u - 1e-9 <= true_es <= es_hi_u + 1e-9))
        stats["Unscreened Uniform EB Width (CRN)"]["width"].append(max(0.0, es_hi_u - es_lo_u))

        # 4. Static Screened Power-Law + Cap Restoration (snapped to G)
        sim_heur = make_crn_pilot()
        _, w_heur = screened_surrogate_with_cap_restoration(l_p, u_p, c_hat, m, eps_target, p=2.0)
        ref_h_mask = w_heur < d_p - 1e-12
        first_h=np.where(ref_h_mask, eb_required_k_on_grid(s0_c,B_span,w_heur,L_eb,k_grid),k_pilot)
        if np.array_equal(first_h,sim_unif.k_cur) and es_hi_u-es_lo_u<=eps_target and np.array_equal(first_h,eb_required_k_on_grid(s0_c,B_span,w_unif,L_eb,k_grid)):
            sim_heur=sim_unif
            lh_f,uh_f=lu_f,uu_f
        else:
            sim_heur.advance_to(np.where(ref_h_mask, eb_required_k_on_grid(s0_c, B_span, w_heur, L_eb, k_grid), k_pilot))
            mu_h, s_h = sim_heur.mean_and_std()
            hw_h = eb_half_width(s_h, sim_heur.k_cur, B_span, L_eb)
            lh_f, uh_f = np.maximum(l_p, mu_h - hw_h), np.minimum(u_p, mu_h + hw_h)
            while (tail_m(uh_f, m) - tail_m(lh_f, m)) / m > eps_target + 1e-12 and np.any(sim_heur.k_cur[ref_h_mask] < k_grid[-1]):
                k_next_h = np.where(ref_h_mask, eb_required_k_on_grid(s_h, B_span, w_heur, L_eb, k_grid), sim_heur.k_cur)
                need_bump = ref_h_mask & (uh_f - lh_f > w_heur + 1e-12) & (k_next_h <= sim_heur.k_cur) & (sim_heur.k_cur < k_grid[-1])
                if np.any(need_bump):
                    cur_rungs = np.searchsorted(k_grid, sim_heur.k_cur[need_bump])
                    k_next_h[need_bump] = k_grid[np.minimum(cur_rungs + 1, len(k_grid) - 1)]
                if np.all(k_next_h <= sim_heur.k_cur):
                    break
                sim_heur.advance_to(np.maximum(sim_heur.k_cur, k_next_h))
                mu_h, s_h = sim_heur.mean_and_std()
                hw_h = eb_half_width(s_h, sim_heur.k_cur, B_span, L_eb)
                lh_f, uh_f = np.maximum(lh_f, mu_h - hw_h), np.minimum(uh_f, mu_h + hw_h)
        es_lo_h, es_hi_h = tail_m(lh_f, m) / m, tail_m(uh_f, m) / m
        tot_h = int(np.sum(sim_heur.k_cur))
        stats["Screened Power-Law + Cap Restore (CRN)"]["paths"].append(tot_h)
        stats["Screened Power-Law + Cap Restore (CRN)"]["stage2_paths"].append(tot_h - pilot_total)
        stats["Screened Power-Law + Cap Restore (CRN)"]["covered"].append(int(es_lo_h - 1e-9 <= true_es <= es_hi_h + 1e-9))
        stats["Screened Power-Law + Cap Restore (CRN)"]["width"].append(max(0.0, es_hi_h - es_lo_h))

        # 5. Safeguarded Adaptive Multi-Batch Alg. 1 (snapped strictly to G on persistent CRN stream)
        sim_ad = make_crn_pilot()
        L_ad, U_ad = l_p.copy(), u_p.copy()
        s_cur, c_cur = s0_c.copy(), c_hat.copy()
        eps_sched = [3.0 * eps_target, 1.8 * eps_target, eps_target]

        for b_i, eps_b in enumerate(eps_sched):
            if (tail_m(U_ad, m) - tail_m(L_ad, m)) / m <= eps_target + 1e-12:
                break
            d_cur = U_ad - L_ad
            _, w_prov = screened_surrogate_with_cap_restoration(L_ad, U_ad, c_cur, m, eps_b, p=2.0)
            if b_i < len(eps_sched) - 1:
                w_b = np.minimum(d_cur, np.maximum(w_prov, w_heur))
            else:
                w_pA, w_pB = np.minimum(d_cur, w_heur), np.minimum(d_cur, w_prov)
                kA = np.where(w_pA < d_cur - 1e-12, eb_required_k_on_grid(s_cur, B_span, w_pA, L_eb, k_grid), sim_ad.k_cur)
                kB = np.where(w_pB < d_cur - 1e-12, eb_required_k_on_grid(s_cur, B_span, w_pB, L_eb, k_grid), sim_ad.k_cur)
                w_b = w_pB if np.sum(np.maximum(0, kB - sim_ad.k_cur)) <= np.sum(np.maximum(0, kA - sim_ad.k_cur)) else w_pA

            need_ref = w_b < d_cur - 1e-12
            k_req_b = np.where(need_ref, np.maximum(sim_ad.k_cur, eb_required_k_on_grid(s_cur, B_span, w_b, L_eb, k_grid)), sim_ad.k_cur)
            sim_ad.advance_to(k_req_b)
            mu_now, s_cur = sim_ad.mean_and_std()
            hw_now = eb_half_width(s_cur, sim_ad.k_cur, B_span, L_eb)
            L_ad, U_ad = np.maximum(L_ad, mu_now - hw_now), np.minimum(U_ad, mu_now + hw_now)
            c_cur = (U_ad - L_ad) * np.sqrt(sim_ad.k_cur.astype(float))

        while (tail_m(U_ad, m) - tail_m(L_ad, m)) / m > eps_target + 1e-12 and np.any(sim_ad.k_cur < k_grid[-1]):
            d_cur = U_ad - L_ad
            _, w_top = screened_surrogate_with_cap_restoration(L_ad, U_ad, c_cur, m, eps_target, p=2.0)
            need_t = w_top < d_cur - 1e-12
            k_top = np.where(need_t, np.maximum(sim_ad.k_cur, eb_required_k_on_grid(s_cur, B_span, w_top, L_eb, k_grid)), sim_ad.k_cur)
            need_bump = need_t & (k_top <= sim_ad.k_cur) & (sim_ad.k_cur < k_grid[-1])
            if np.any(need_bump):
                cur_rungs = np.searchsorted(k_grid, sim_ad.k_cur[need_bump])
                k_top[need_bump] = k_grid[np.minimum(cur_rungs + 1, len(k_grid) - 1)]
            if np.all(k_top <= sim_ad.k_cur):
                break
            sim_ad.advance_to(k_top)
            mu_now, s_cur = sim_ad.mean_and_std()
            hw_now = eb_half_width(s_cur, sim_ad.k_cur, B_span, L_eb)
            L_ad, U_ad = np.maximum(L_ad, mu_now - hw_now), np.minimum(U_ad, mu_now + hw_now)
            c_cur = (U_ad - L_ad) * np.sqrt(sim_ad.k_cur.astype(float))

        es_lo_a, es_hi_a = tail_m(L_ad, m) / m, tail_m(U_ad, m) / m
        tot_a = int(np.sum(sim_ad.k_cur))
        stats["Adaptive Multi-Batch Alg. 1 (CRN)"]["paths"].append(tot_a)
        stats["Adaptive Multi-Batch Alg. 1 (CRN)"]["stage2_paths"].append(tot_a - pilot_total)
        stats["Adaptive Multi-Batch Alg. 1 (CRN)"]["covered"].append(int(es_lo_a - 1e-9 <= true_es <= es_hi_a + 1e-9))
        stats["Adaptive Multi-Batch Alg. 1 (CRN)"]["width"].append(max(0.0, es_hi_a - es_lo_a))

        for key,lo,hi,sim in [("uniform",lu_f,uu_f,sim_unif),("screened",lh_f,uh_f,sim_heur),("adaptive",L_ad,U_ad,sim_ad)]:
            assert np.all(np.isin(sim.k_cur,k_grid))
            print("CHECKMC",rep,key,int(np.sum(lo>hi)),int(np.sum(sim.k_cur==k_grid[-1])),(tail_m(hi,m)-tail_m(lo,m))/m,flush=True)
        print("ROW",rep,*[str(stats[name]["paths"][-1])+","+str(stats[name]["width"][-1])+","+str(stats[name]["covered"][-1]) for name in policy_names],flush=True)
    print(f"  Completed {n_reps} macro-replications in {time.perf_counter()-t_mc:.2f}s (Pilot paths = {pilot_total:,d}):")
    out_rows = []
    ref_paths = float(np.mean(stats["Screened Power-Law + Cap Restore (CRN)"]["paths"]))
    for name in policy_names:
        mp = float(np.mean(stats[name]["paths"]))
        s2p = float(np.mean(stats[name]["stage2_paths"]))
        cov = 100.0 * float(np.mean(stats[name]["covered"]))
        mw = float(np.mean(stats[name]["width"]))
        rel = mp / max(ref_paths, 1.0)
        out_rows.append({
            "policy": name,
            "mean_total_paths": round(mp),
            "mean_stage2_paths": round(s2p),
            "rel_paths_vs_screened": round(rel, 3),
            "mean_interval_width": round(mw, 4),
            "empirical_coverage_pct": round(cov, 2),
        })
        print(f"  * {name:38s} | total={round(mp):11,d} (Stage2+={round(s2p):10,d}) ({rel:5.2f}x) | width={mw:.4f} | cov={cov:6.2f}%")

    csv_path = os.path.join(out_dir, "suite3_crn_exotic_mc.csv")
    with open(csv_path, "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=["policy", "mean_total_paths", "mean_stage2_paths", "rel_paths_vs_screened", "mean_interval_width", "empirical_coverage_pct"])
        w_csv.writeheader()
        w_csv.writerows(out_rows)

    meta = {"N": N, "m": m, "n_reps": n_reps, "eps": eps_target, "true_es": true_es,
            "k_pilot": k_pilot, "n_grid": n_grid, "k_max_grid": int(k_grid[-1])}
    return out_rows, meta


# ==============================================================================
# PART 5: EXPORT READY-TO-INCLUDE PDFLATEX TABLES FOR SECTION 8
# ==============================================================================

def write_suite3_latex_table(s3_rows: List[Dict], s3_meta: Dict, out_dir: str) -> List[str]:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Engine B: Bounded Short-Put Stress Book ($K=40, S_0=44$) with Unknown Variance (Geometric-Grid Empirical-Bernstein, $|\\mathcal{{G}}|={s3_meta['n_grid']}$, pilot $k_0={s3_meta['k_pilot']}$) under Persistent CRN ($N={s3_meta['N']}$, $m={s3_meta['m']}$, $p=2$, target width $\\varepsilon={s3_meta['eps']:.2f}$, nominal confidence $99\\%$ across ${s3_meta['n_reps']}$ macro-replications).}}",
        "\\label{tab:suite3_crn}",
        "\\small",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        "Allocation Policy & Mean Total & Stage-2+ Added & Rel.\\ Paths & Mean Interval & Empirical \\\\",
        " & Paths ($\\sum k_i$) & Paths ($\\sum (k_i-k_0)$) & (vs.\\ Static Ours) & Width & Coverage (\\%) \\\\",
        "\\midrule",
    ]
    for r in s3_rows:
        pol = r["policy"].replace("&", "\\&")
        lines.append(
            f"{pol} & {r['mean_total_paths']:,d} & {r['mean_stage2_paths']:,d} & "
            f"${r['rel_paths_vs_screened']:.2f}\\times$ & {r['mean_interval_width']:.4f} & {r['empirical_coverage_pct']:.1f}\\% \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    tex_path = os.path.join(out_dir, "suite3_table.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Export] Wrote Suite 3 pdflatex table to {tex_path}")
    return lines


def write_latex_tables(s2_rows: List[Dict], s2_meta: Dict, s3_rows: List[Dict], s3_meta: Dict, s4_rows: List[Dict], out_dir: str):
    s3_lines = write_suite3_latex_table(s3_rows, s3_meta, out_dir)
    tex_path = os.path.join(out_dir, "section8_tables.tex")
    lines = [
        "% Auto-generated by frtb_multiprecision_benchmark.py",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Engine A: Dyadic-Cached Short Down-and-Out Put Crank--Nicolson PDE Book ($N={s2_meta['N']}$, $m={s2_meta['m']}$, $p=1$, target $\\varepsilon={s2_meta['eps']:.4f}$, active tail scenarios $|\\mathcal{{A}}|={s2_meta['n_active']}$, LT-MIOA certified optimality gap ${s2_meta['opt_gap_pct']:.3f}\\%$ in ${s2_meta['cuts']}$ cuts).}}",
        "\\label{tab:suite2_pde}",
        "\\small",
        "\\begin{tabular}{@{}lrrrrcc@{}}",
        "\\toprule",
        "Allocation Policy & Refined & Model Work & PDE Node-Steps & Rel.\\ Steps & True $\\operatorname{ES}_m$ & Refined \\\\",
        " & Scenarios & ($K(w)$) & ($\\sum M_x M_t$) & (vs.\\ LT-MIOA) & Covered & Brackets Valid \\\\",
        "\\midrule",
    ]
    for r in s2_rows:
        pol = r["policy"].replace("&", "\\&")
        cov_s = "Yes" if r["es_covered"] else "No"
        lines.append(
            f"{pol} & {r['scenarios_refined']:,d} & {r['model_work']:,.0f} & {r['actual_pde_node_steps']:,d} & "
            f"${r['rel_pde_steps_vs_lt']:.2f}\\times$ & {cov_s} & {r['refined_brackets_valid']} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Multi-parameter sensitivity grid on $N={s2_meta['N']}$ staggered barrier-put brackets across tail size $m$, tolerance ratio $\\varepsilon / W_m(d)$, and solver power-law exponent $p$.}}",
        "\\label{tab:suite4_sweep}",
        "\\small",
        "\\begin{tabular}{@{}rrrrrrrrr@{}}",
        "\\toprule",
        "$m$ ($\\alpha$) & $\\varepsilon / W_m(d)$ & $p$ & Core $|\\mathcal{K}|$ & Unif.\\ / Opt & Eq.\\ / Opt & Heur.\\ Excess & LT-MIOA Gap & Solve (s) \\\\",
        "\\midrule",
    ]
    for rs in s4_rows:
        lines.append(
            f"{rs['m']} (${rs['alpha_pct']:.1f}\\%$) & {rs['eps_ratio']:.2f} & {rs['p']:.1f} & {rs['core_K']} & "
            f"${rs['unif_x']:.1f}\\times$ & ${rs['eq_x']:.2f}\\times$ & $+{rs['heur_excess_pct']:.2f}\\%$ & "
            f"${rs['lt_gap_pct']:.3f}\\%$ & {rs['lt_sec']:.2f} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ] + s3_lines + [""]
    with open(tex_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[Export] Wrote complete pdflatex tables to {tex_path}")


def main():
    parser = argparse.ArgumentParser(description="FRTB Multi-Precision ES Benchmark Suite")
    parser.add_argument("--mode", choices=["quick", "full"], default="full", help="quick (small instances, about 1 minute) or full (paper settings; about 30 minutes on 2 CPU cores without a GPU)")
    parser.add_argument("--suite3-only", action="store_true", help="Run only Suite 3 (Geometric-Grid CRN Monte Carlo)")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4), help="CPU worker processes for PDE")
    parser.add_argument("--no-gpu", action="store_true", help="Disable PyTorch CUDA even if available")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    use_gpu = (not args.no_gpu) and HAS_TORCH_CUDA
    quick = (args.mode == "quick")

    print("=" * 78)
    print(f"Multi-Precision ES Benchmark | Mode: {args.mode.upper()} | CPU Workers: {args.workers} | GPU: {TORCH_DEVICE_NAME if use_gpu else 'CPU Mode'}")
    print("=" * 78)

    t_all = time.perf_counter()
    N_mc = 400 if quick else 2000
    m_mc = 10 if quick else 50
    reps_mc = 60 if quick else 400

    if args.suite3_only:
        s3_rows, s3_meta = run_suite3_crn_mc(N=N_mc, m=m_mc, n_reps=reps_mc, use_gpu=use_gpu, out_dir=args.out_dir)
        write_suite3_latex_table(s3_rows, s3_meta, out_dir=args.out_dir)
        print(f"\nSuite 3 finished cleanly in {time.perf_counter() - t_all:.2f}s. Artifacts saved in '{args.out_dir}/'.")
        return

    run_suite1_theory_audit(quick=quick, out_dir=args.out_dir)

    N_pde = 240 if quick else 2000
    m_pde = 6 if quick else 50
    s2_rows, s2_meta, s4_rows = run_suite2_and_suite4_pde(N=N_pde, m=m_pde, workers=args.workers, quick=quick, out_dir=args.out_dir)
    s3_rows, s3_meta = run_suite3_crn_mc(N=N_mc, m=m_mc, n_reps=reps_mc, use_gpu=use_gpu, out_dir=args.out_dir)

    write_latex_tables(s2_rows, s2_meta, s3_rows, s3_meta, s4_rows, out_dir=args.out_dir)
    print(f"\nAll 4 suites finished cleanly in {time.perf_counter() - t_all:.2f}s. Artifacts saved in '{args.out_dir}/'.")


if __name__ == "__main__":
    main()