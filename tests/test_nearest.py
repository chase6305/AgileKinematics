"""Checks on weighted redundant IK independent of the subdivision strategy."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from diana_7_solver import Diana7Configuration, Diana7Solver

Q = np.array([2.279357, 1.116216, 1.943361, 0.798542, -2.641776, 2.789643, 0.711002])


def test_nearest_improves_grid_and_matches_local_minimum():
    solver = Diana7Solver()
    t = solver.get_fk(Q)
    seed = np.zeros(7)
    r = solver.get_nearest_ik(t, seed, cost_tolerance=1.0e-6)
    assert r.converged and 0 <= r.gap <= 1e-6
    assert r.cells > 0
    ok, sampled = solver.get_ik(t, seed, search_mode="global")
    assert ok and r.cost < np.linalg.norm(sampled) - 1.0e-4
    signs = solver.get_configuration(r.joints).signs

    def cost(value):
        ok, x = solver.solve_configuration(t, Diana7Configuration(*signs, value), seed)
        return np.linalg.norm(x - seed) if ok else np.inf

    # Independent scalar minimizer on the best local component.
    ref = minimize_scalar(
        cost, bounds=(0.94, 0.94199), method="bounded", options={"xatol": 1e-13}
    )
    assert ref.success and r.lower_bound <= ref.fun + 1e-9
    assert abs(r.cost - ref.fun) < 1.0e-6
    np.testing.assert_allclose(solver.get_fk(r.joints), t, atol=1.1e-8, rtol=0)


@pytest.mark.parametrize("mode", ["default", "soft"])
def test_nearest_weighted_bound(mode):
    solver = Diana7Solver(mode)
    rng = np.random.default_rng(21)
    lo, hi = solver.lower_position_limits, solver.upper_position_limits
    for _ in range(7):
        q = rng.uniform(lo, hi)
        t = solver.get_fk(q)
        seed = rng.uniform(lo - 1, hi + 1)
        weights = rng.uniform(0.1, 1.5, 7)
        weights[rng.integers(0, 7)] = 0.0
        solver.set_ik_nearst_weight(weights)
        r = solver.get_nearest_ik(t, seed)
        assert r.joints is not None and 0 <= r.lower_bound <= r.cost
        assert r.cost == pytest.approx(np.linalg.norm((r.joints - seed) * weights))
        assert np.all((r.joints >= lo) & (r.joints <= hi))
        np.testing.assert_allclose(solver.get_fk(r.joints), t, atol=1.1e-8, rtol=0)
        # Known input and a dense independent J7 quartic give feasible upper bounds.
        assert r.lower_bound <= np.linalg.norm((q - seed) * weights) + 1.0e-8
        ok, grid = solver.get_ik(t, seed, 1001, search_mode="analytical")
        assert ok and r.lower_bound <= np.linalg.norm((grid - seed) * weights) + 1.0e-8
        if r.converged:
            assert r.gap <= 1.0e-4


def test_nearest_reports_limits():
    solver = Diana7Solver()
    t = solver.get_fk(Q)
    seed = np.zeros(7)
    r = solver.get_nearest_ik(t, seed, max_cells=1)
    assert r.reason == "budget" and not r.converged and r.cells <= 1
    assert r.joints is not None and r.gap > 0
    np.testing.assert_allclose(solver.get_fk(r.joints), t, atol=1.1e-8, rtol=0)
    r = solver.get_nearest_ik(t, seed, angle_tolerance=1.0, cost_tolerance=1e-10)
    assert r.reason == "resolution" and not r.converged
    t[0, 3] = 30
    r = solver.get_nearest_ik(t, seed)
    assert r.reason == "empty" and r.joints is None and np.isinf(r.gap)
    assert solver.get_ik(t, seed, search_mode="nearest") == (False, None)


def test_nearest_zero_cost_and_lock():
    solver = Diana7Solver()
    t = solver.get_fk(Q)
    r = solver.get_nearest_ik(t, Q)
    assert r.converged and r.cost == r.gap == 0
    lo, hi = solver.lower_position_limits.copy(), solver.upper_position_limits.copy()
    lo[5] = hi[5] = Q[5]
    solver.set_position_limits(lo, hi)
    solver.set_ik_nearst_weight(np.zeros(7))
    r = solver.get_nearest_ik(t, np.zeros(7))
    assert r.converged and r.cost == 0 and r.joints[5] == Q[5]


@pytest.mark.parametrize(
    "kw",
    [
        {"max_cells": 0},
        {"max_cells": True},
        {"angle_tolerance": 0},
        {"cost_tolerance": np.nan},
    ],
)
def test_invalid_nearest(kw):
    with pytest.raises(ValueError):
        Diana7Solver().get_nearest_ik(np.eye(4), Q, **kw)


@pytest.mark.parametrize("q2", [0.0, np.pi, -np.pi])
def test_weighted_shoulder_at_both_poles(q2):
    solver = Diana7Solver()
    q = np.array([0.3, q2, 0.7, 1.0, -0.4, 0.8, -0.2])
    lo, hi = solver.lower_position_limits.copy(), solver.upper_position_limits.copy()
    lo[[1, 3]] = hi[[1, 3]] = q[[1, 3]]
    solver.set_position_limits(lo, hi)
    solver.set_ik_nearst_weight([2, 1, 1, 1, 1, 1, 1])
    seed = q.copy()
    seed[[0, 2]] = 0
    t = solver.get_fk(q)
    result = solver.get_nearest_ik(t, seed, cost_tolerance=1e-7)
    # Minimize 4*q1² + q3² under q1 + sign*q3 = total.
    sign = 1 if q2 == 0 else -1
    total = q[0] + sign * q[2]
    expected = q.copy()
    expected[[0, 2]] = [total / 5, sign * 4 * total / 5]
    assert result.converged and result.gap <= 1e-7
    np.testing.assert_allclose(result.joints, expected, atol=1e-10)


@pytest.mark.parametrize("axis", [4, 6])
def test_nearest_optimizes_free_coordinate(axis):
    solver = Diana7Solver()
    q = np.array([0.3, -0.5, 0.7, 1.0, -0.4, 0.8, -0.2])
    if axis == 4:
        # A=0, J5 rotates the shoulder without affecting J6 or J7.
        q[3] = np.arccos(0.0528 / np.hypot(0.065, 0.4586)) - np.arctan2(0.4586, 0.065)
    else:
        # The shoulder-to-flange direction coincides with the flange z axis.
        q[4] = 0.0
        a, b = solver._elbow(q[3])
        x, y, _ = np.array([a - 0.0122, 0, b]) @ solver._origins[5, :3, :3]
        q[5] = np.arctan2(y, x) + np.arccos(-0.087 / np.hypot(x, y))
    seed = q.copy()
    seed[axis] += 1
    t = solver.get_fk(q)
    ok, fixed = solver.solve_q4(t, q[3], seed)
    result = solver.get_nearest_ik(t, seed, cost_tolerance=1e-6)
    assert ok and result.converged and result.gap <= 1e-6
    assert result.cost < np.linalg.norm(fixed - seed) - 1e-4
    assert result.joints[3] == pytest.approx(q[3])
    assert q[axis] < result.joints[axis] < seed[axis]
    np.testing.assert_allclose(solver.get_fk(result.joints), t, atol=1e-10)


def test_pole_minimizes_distance_to_original_out_of_bounds_seed():
    solver = Diana7Solver()
    q = np.array([0.2, 0.0, 0.4, 1.0, -0.4, 0.8, -0.2])
    lo, hi = solver.lower_position_limits.copy(), solver.upper_position_limits.copy()
    lo[[0, 1, 2, 3]] = [-1.0, 0.0, -1.0, 1.0]
    hi[[0, 1, 2, 3]] = [1.0, 0.0, 1.0, 1.0]
    solver.set_position_limits(lo, hi)
    t = solver.get_fk(q)
    seed = q.copy()
    seed[[0, 2]] = [1.2, 0.0]
    expected = q.copy()
    expected[[0, 2]] = [0.9, -0.3]
    config = solver.get_configuration(q)
    for ok, row in [
        solver.solve_configuration(t, config, seed),
        solver.solve_q4(t, q[3], seed),
        solver.get_ik(t, seed, search_mode="closed_form"),
        solver.get_ik(t, seed, search_mode="nearest"),
    ]:
        assert ok
        np.testing.assert_allclose(row, expected, atol=1e-10)
