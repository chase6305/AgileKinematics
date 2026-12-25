from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from diana_7_solver import Diana7Configuration, Diana7Solver

Q = np.array([2.279357, 1.116216, 1.943361, 0.798542, -2.641776, 2.789643, 0.711002])


def test_eight_distinct_configurations(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("configuration IK must not search or iterate")

    s = Diana7Solver()
    monkeypatch.setattr(s, "_correct", forbidden)
    monkeypatch.setattr(np, "linspace", forbidden)
    t = s.get_fk(Q)
    solutions = []
    for signs in product((-1, 1), repeat=3):
        config = Diana7Configuration(*signs, Q[3])
        ok, q = s.solve_configuration(t, config, np.zeros(7))
        assert ok and s.get_configuration(q) == config
        np.testing.assert_allclose(s.get_fk(q), t, atol=1e-12, rtol=0)
        solutions.append(q)
    assert len(np.unique(np.round(solutions, 8), axis=0)) == 8


@pytest.mark.parametrize("mode", ["default", "soft"])
def test_config_round_trip(mode):
    s = Diana7Solver(mode)
    base = np.eye(4)
    base[:3, 3] = [0.3, 0.4, -0.1]
    s.world_to_base = base
    tcp = np.eye(4)
    tcp[:3, 3] = [0.04, 0.05, 0.12]
    s.set_tcp(tcp)
    qs = np.random.default_rng(13).uniform(
        s.lower_position_limits, s.upper_position_limits, (64, 7)
    )
    for q, t in zip(qs, s.get_fk(qs), strict=True):
        c = s.get_configuration(q)
        assert any(lo <= q[3] <= hi for lo, hi in s.get_q4_intervals(t))
        ok, x = s.solve_configuration(t, c, np.zeros(7))
        assert ok
        np.testing.assert_allclose((x - q + np.pi) % (2 * np.pi) - np.pi, 0, atol=1e-8)


def test_intervals_and_limits():
    s = Diana7Solver()
    t = s.get_fk(Q)
    ((lo, hi),) = s.get_q4_intervals(t)
    assert lo == pytest.approx(0.5622889130)
    assert hi == pytest.approx(0.9420066795)
    c = s.get_configuration(Q)
    for q4 in [lo - 0.001, hi + 0.001]:
        assert s.solve_configuration(t, replace(c, redundancy=q4), Q) == (False, None)
    # Geometric intervals deliberately ignore the six other joint limits.
    lower = s.lower_position_limits.copy()
    lower[1] = 0
    s.set_position_limits(lower, s.upper_position_limits)
    assert s.get_q4_intervals(t) == [(lo, hi)]
    assert s.solve_configuration(t, replace(c, shoulder=-1), Q) == (False, None)
    assert s.get_q4_intervals(s.get_fk(np.zeros(7)))[0] == (0.0, 0.0)
    t[0, 3] = 10
    assert s.get_q4_intervals(t) == []


def test_configuration_validation():
    with pytest.raises(ValueError):
        Diana7Configuration(1, 0, -1, 0.5)
    with pytest.raises(ValueError):
        Diana7Configuration(-1, 1, 1, np.nan)


def test_all_limit_intervals_against_configuration_ik():
    s = Diana7Solver()
    t = s.get_fk(Q)
    ((left, right),) = s.get_q4_intervals(t)
    for signs in product((-1, 1), repeat=3):
        c = Diana7Configuration(*signs, Q[3])
        ranges = s.get_feasible_q4_intervals(t, c)
        assert any(lo < Q[3] < hi for lo, hi in ranges.feasible)
        assert sum(hi - lo for lo, hi in ranges.uncertain) < 1e-4
        for angle in np.linspace(left, right, 65):
            if any(lo <= angle <= hi for lo, hi in ranges.uncertain):
                continue
            ok, _ = s.solve_configuration(t, replace(c, redundancy=angle), Q)
            assert ok == any(lo <= angle <= hi for lo, hi in ranges.feasible)


@pytest.mark.parametrize("index", range(7))
def test_narrow_joint_window(index):
    s = Diana7Solver()
    t = s.get_fk(Q)
    c = s.get_configuration(Q)
    lo, hi = s.lower_position_limits.copy(), s.upper_position_limits.copy()
    lo[index], hi[index] = Q[index] - 1e-5, Q[index] + 1e-5
    s.set_position_limits(lo, hi)
    ranges = s.get_feasible_q4_intervals(t, c, tolerance=1e-8)
    assert any(l <= Q[3] <= r for l, r in ranges.feasible)
    for l, r in ranges.feasible:
        for angle in (l, (l + r) / 2, r):
            ok, x = s.solve_configuration(t, replace(c, redundancy=angle), Q)
            assert ok and lo[index] <= x[index] <= hi[index]


def test_interval_uncertainty():
    s = Diana7Solver()
    t = s.get_fk(Q)
    c = s.get_configuration(Q)
    assert s.get_feasible_q4_intervals(t, c, max_cells=1).uncertain
    with pytest.raises(ValueError):
        s.get_feasible_q4_intervals(t, c, tolerance=0)
    s.set_position_limits(Q, Q)
    ranges = s.get_feasible_q4_intervals(t, c)
    assert ranges.uncertain == ((Q[3], Q[3]),)


@pytest.mark.parametrize("mode", ["default", "soft"])
@pytest.mark.parametrize("budget", [1, 96, 32768])
def test_all_branches_match_individual_bounds(mode, budget):
    solver = Diana7Solver(mode)
    target = solver.get_fk(Q)
    results = solver.get_all_feasible_q4_intervals(target, max_cells=budget)
    assert set(results) == set(product((-1, 1), repeat=3))
    for key, result in results.items():
        config = Diana7Configuration(*key, Q[3])
        assert result == solver.get_feasible_q4_intervals(
            target, config, max_cells=budget
        )
    if budget == 1:
        assert all(not z.feasible and z.uncertain for z in results.values())


def test_all_branches_respect_current_geometry_and_limits():
    solver = Diana7Solver()
    target = solver.get_fk(Q)
    config = solver.get_configuration(Q)
    key = config.signs
    before = solver.get_all_feasible_q4_intervals(target)[key]
    assert any(l <= Q[3] <= r for l, r in before.feasible)
    assert len(before.feasible) == 2
    lo, hi = solver.lower_position_limits.copy(), solver.upper_position_limits.copy()
    hi[1] = -0.1
    solver.set_position_limits(lo, hi)
    after = solver.get_all_feasible_q4_intervals(target)
    assert not after[key].feasible
    assert any(z.feasible for z in after.values())
    target[0, 3] += 10
    empty = solver.get_all_feasible_q4_intervals(target)
    assert len(empty) == 8
    assert all(not z.feasible and not z.uncertain for z in empty.values())


@pytest.mark.parametrize(
    "kwargs", [{"max_cells": 0}, {"max_cells": True}, {"tolerance": np.nan}]
)
def test_bad_interval_options(kwargs):
    with pytest.raises(ValueError):
        Diana7Solver().get_all_feasible_q4_intervals(np.eye(4), **kwargs)


@pytest.mark.parametrize("locked", [0, 1, 2])
@pytest.mark.parametrize("free", [4, 6])
def test_free_axis_with_locked_shoulder(free, locked, monkeypatch):
    """Holding the free angle at the seed would violate the shoulder lock."""
    solver = Diana7Solver()
    q = Q.copy()
    if free == 4:
        # A = 0. The free J5 still changes the shoulder rotation.
        q[3] = np.arccos(0.0528 / np.hypot(0.065, 0.4586)) - np.arctan2(0.4586, 0.065)
    else:
        # V = 0 and U = e + x*cos(J6) + y*sin(J6) = 0.
        q[4] = 0.0
        a, b = solver._elbow(q[3])
        x, y, _ = np.array([a - 0.0122, 0, b]) @ solver._origins[5, :3, :3]
        q[5] = (np.arctan2(y, x) + np.arccos(-0.087 / np.hypot(x, y)) + np.pi) % (
            2 * np.pi
        ) - np.pi
    lo, hi = solver.lower_position_limits.copy(), solver.upper_position_limits.copy()
    lo[locked] = hi[locked] = q[locked]
    solver.set_position_limits(lo, hi)
    target = solver.get_fk(q)
    config = solver.get_configuration(q)
    monkeypatch.setattr(solver, "_correct", None)
    monkeypatch.setattr(np, "linspace", None)
    ok, row = solver.solve_configuration(target, config, np.zeros(7))
    assert ok and row[locked] == q[locked]
    np.testing.assert_allclose(solver.get_fk(row), target, atol=1e-11, rtol=0)
    mask, rows = solver.solve_configurations(target, [config], np.zeros(7))
    assert mask[0]
    np.testing.assert_array_equal(rows[0], row)
    if free == 4:
        ok, row = solver.solve_q7(target, q[6], np.zeros(7), analytical=True)
    else:
        ok, row = solver.solve_q5(target, q[4], np.zeros(7))
    assert ok and row[locked] == q[locked]
    np.testing.assert_allclose(solver.get_fk(row), target, atol=1.1e-8, rtol=0)


@pytest.mark.parametrize("q2", [0.0, np.pi, -np.pi])
def test_locked_shoulder_phase_roundoff(q2):
    solver = Diana7Solver()
    q = Q.copy()
    q[1] = q2
    lo, hi = solver.lower_position_limits.copy(), solver.upper_position_limits.copy()
    lo[:3] = hi[:3] = q[:3]
    solver.set_position_limits(lo, hi)
    t = solver.get_fk(q)
    config = solver.get_configuration(q)
    seed = np.zeros(7)
    mask, rows = solver.solve_configurations(t, [config], seed)
    assert mask[0]
    for ok, row in [
        solver.solve_configuration(t, config, seed),
        solver.solve_q4(t, q[3], seed),
        (mask[0], rows[0]),
    ]:
        assert ok
        np.testing.assert_array_equal(row[:3], q[:3])
        np.testing.assert_allclose(solver.get_fk(row), t, rtol=0, atol=1e-10)
    # Expanding the winding candidate set must not admit a genuinely
    # incompatible locked shoulder at the same J4.
    q[0] += 0.001
    ok, _ = solver.solve_q4(solver.get_fk(q), q[3], seed)
    assert not ok
