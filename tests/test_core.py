"""Fast tests of the certification oracle, the allocation, and the algorithms (about 15 seconds)."""

import itertools
import math

import numpy as np
import pytest

import frtb_multiprecision_benchmark as fb
import supplementary_checks as sc


def direct_worst_width(l, u, w, m):
    """Theorem 3.4 by direct evaluation at every breakpoint."""
    return max(fb.phi_m_at_t(l, u, w, float(t), m) for t in np.r_[l, u - w]) / m


def test_example_31_values():
    l, u, w = np.array([5.0, 0.0]), np.array([5.0, 10.0]), np.array([0.0, 2.0])
    assert fb.exact_worst_width(l, u, w, 1)[0] == pytest.approx(2.0)


@pytest.mark.parametrize("oracle", [fb.exact_worst_width, fb.fast_core_wm])
def test_oracle_matches_direct_evaluation_with_unrefined_scenarios(oracle):
    # w = u - l makes u - w fall below l by rounding, which the sweep must tolerate.
    rng = np.random.default_rng(11)
    for _ in range(3000):
        n = int(rng.integers(2, 12))
        m = int(rng.integers(1, n + 1))
        l, u, d = sc.random_brackets(rng, n)
        w = np.where(rng.random(n) < 0.5, d, d * rng.uniform(0.02, 1.0, n))
        assert oracle(l, u, w, m)[0] == pytest.approx(direct_worst_width(l, u, w, m), abs=1e-9)


def test_common_threshold_against_enumeration():
    assert sc.check_common_threshold(np.random.default_rng(1), 500) == 0


def test_deep_overlap_equivalence():
    assert sc.check_deep_overlap(np.random.default_rng(2), 2000) == 0


def test_two_parameter_allocation_is_not_beaten():
    assert sc.check_two_parameter(np.random.default_rng(3), 40) == 0


def test_cap_restoration():
    assert sc.check_cap_restoration(np.random.default_rng(4), 500) == 0


def test_lt_mioa_and_lower_bound():
    assert sc.check_lt_mioa(np.random.default_rng(5), 10) == 0


def test_overlap_at_the_solution_is_not_sufficient():
    """Remark 4.3: a plan that keeps one cap is feasible and cheaper than the two-parameter plan."""
    l, u = np.array([-5.0, -5.0, 0, 0, 0]), np.array([11.0, 11.0, 0, 0, 0])
    c = np.array([16.0, 16.0, 1.0, 1.0, 1.0])
    d, m, eps = u - l, 3, 19.0 / 3.0
    split, _, _ = fb.solve_overlapping_kkt(d, c, m, m * eps, 2.0)
    keep_cap = np.array([8.0, 16.0, 0, 0, 0])
    assert split[:2] == pytest.approx([9.5, 9.5])
    for w in (split, keep_cap):
        assert fb.exact_worst_width(l, u, w, m)[0] <= eps + 1e-9
    assert fb.incremental_work(keep_cap, d, c, 2.0) == pytest.approx(3.0)
    assert fb.incremental_work(split, d, c, 2.0) == pytest.approx(3.67313, abs=1e-4)
    assert fb.solve_lt_mioa(l, u, c, m, eps, p=2.0)["ub"] == pytest.approx(3.0, rel=2e-3)


def test_partition_reduction_optimum():
    """Theorem 5.1: solvable Partition instances have optimal cost exactly 3S."""
    for a, solvable in (((1, 5, 6), True), ((2, 4, 5, 9), False)):
        a = np.array(a, dtype=float)
        S = a.sum() / 2
        subsets = (sum(x) for r in range(len(a) + 1) for x in itertools.combinations(a, r))
        assert any(math.isclose(x, S) for x in subsets) == solvable
        cost, _ = fb.fptas_anchored_fixed_nu(-5 * a, 11 * a, 16 * a ** 1.5, 0.0, 0.0, 3 * S, p=2.0, delta=0.05)
        assert cost >= 3 * S - 1e-6
        if solvable:
            assert cost <= 1.05 * 3 * S + 1e-6


def test_table3_and_example31_are_seed_reproducible():
    assert sc.check_lower_corner() == (0, 1329, 0)
    rows = sc.table3()
    assert [r["two_parameter_work"] for r in rows] == [145131, 126505, 88720, 31402]
    assert {r["uniform_work"] for r in rows} == {147858}


def test_sample_size_ladder():
    grid = fb.build_geometric_grid(64)
    assert (len(grid), grid[0], grid[-1]) == (21, 64, 212817)
    assert list(fb.snap_to_grid(np.array([1, 64, 65, 10 ** 9]), grid)) == [64, 64, 96, 212817]


def test_pde_converges_to_closed_form():
    args = (100.0, 114.0, 80.0, 0.5, 0.035, 0.24)
    exact = fb.bs_dao_put_exact(*args)
    errors = [abs(fb.crank_nicolson_dao_put(*args, M_x=k)[0] - exact) for k in (48, 192)]
    assert errors[1] < errors[0] and errors[1] < 1e-2
