from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from diana_7_solver import Diana7Configuration, Diana7Solver


@pytest.mark.parametrize("mode", ["default", "soft"])
def test_batch_and_scalar_same_rows(mode):
    solver = Diana7Solver(mode)
    q = np.array(
        [2.279357, 1.116216, 1.943361, 0.798542, -2.641776, 2.789643, 0.711002]
    )
    base = np.eye(4)
    base[:3, 3] = [0.7, -0.1, 0.06]
    solver.world_to_base = base
    tcp = np.eye(4)
    tcp[:3, 3] = [0.05, -0.07, 0.1]
    solver.set_tcp(tcp)
    target = solver.get_fk(q)
    seed = np.array([0.0, 0.0, 0.0, 0.0, -3.9, -4.0, 5.7])
    configs = [
        Diana7Configuration(*signs, angle)
        for signs in product((-1, 1), repeat=3)
        for angle in [0.4, 0.69, q[3], 0.83, 0.89, 5.0]
    ]
    configs.extend(configs[:4])
    mask, rows = solver.solve_configurations(target, iter(configs), seed)
    assert mask.any() and not mask.all()
    assert rows.shape == (len(configs), 7)
    assert not rows[~mask].any()
    for i, c in enumerate(configs):
        ok, x = solver.solve_configuration(target, c, seed)
        assert ok == mask[i]
        if ok:
            np.testing.assert_allclose(rows[i], x, atol=1e-12)


def test_batch_singular_and_empty():
    solver = Diana7Solver()
    q = np.array([1.0, 0.0, -0.2, 1.7, 0.4, 0.5, 0.6])
    t = solver.get_fk(q)
    c = solver.get_configuration(q)
    seed = np.zeros(7)
    empty, rows = solver.solve_configurations(t, [], seed)
    assert empty.shape == (0,) and rows.shape == (0, 7)
    mask, rows = solver.solve_configurations(t, [c, replace(c, shoulder=-1)], seed)
    assert mask.all()
    for row in rows:
        np.testing.assert_allclose(solver.get_fk(row), t, atol=1e-8)
    with pytest.raises(TypeError):
        solver.solve_configurations(t, [c, None], seed)


@pytest.mark.parametrize("index", range(7))
@pytest.mark.parametrize("width", [0.0, 1e-6])
def test_interval_mode_joint_lock(monkeypatch, index, width):
    s = Diana7Solver()
    q = np.array([0.42, -0.59, 1.12, 1.46, -0.91, 1.23, 0.91])
    target = s.get_fk(q)
    lo, hi = s.lower_position_limits.copy(), s.upper_position_limits.copy()
    lo[index], hi[index] = q[index] - width, q[index] + width
    s.set_position_limits(lo, hi)

    def forbidden(*args, **kwargs):
        pytest.fail("Interval IK should not use a uniform grid or DLS")

    monkeypatch.setattr(s, "_correct", forbidden)
    monkeypatch.setattr(np, "linspace", forbidden)
    ok, x = s.get_ik(target, np.zeros(7), search_mode="interval")
    assert ok and np.all((x >= lo) & (x <= hi))
    np.testing.assert_allclose(s.get_fk(x), target, atol=1.1e-8, rtol=0)


def test_infeasible_joint_box_rejected():
    solver = Diana7Solver()
    t = solver.get_fk([0.42, -0.59, 1.12, 1.46, -0.91, 1.23, 0.91])
    solver.set_position_limits(np.zeros(7), np.zeros(7))
    assert solver.get_ik(t, np.zeros(7), search_mode="interval") == (False, None)


Q = np.array([2.279357, 1.116216, 1.943361, 0.798542, -2.641776, 2.789643, 0.711002])


def check_path(solver, q, path, step):
    rows = path.joints
    np.testing.assert_array_equal(rows[0], q)
    assert np.all(rows >= solver.lower_position_limits)
    assert np.all(rows <= solver.upper_position_limits)
    assert np.max(abs(np.diff(rows, axis=0))) <= step
    assert np.max(abs(solver.get_fk(rows) - solver.get_fk(q))) < 1e-10
    assert {solver.get_configuration(x).signs for x in rows} == {
        solver.get_configuration(q).signs
    }


@pytest.mark.parametrize("goal", [0.7, 0.86])
def test_trace_connected(goal):
    solver = Diana7Solver()
    path = solver.trace_q4(Q, goal, max_joint_step=0.01)
    check_path(solver, Q, path, 0.01)
    assert path.reached and path.joints[-1, 3] == goal
    assert np.all(np.diff(path.joints[:, 3]) * (goal - Q[3]) > 0)


def test_trace_disconnected():
    solver = Diana7Solver()
    zones = solver.get_feasible_q4_intervals(
        solver.get_fk(Q), solver.get_configuration(Q)
    )
    assert zones.feasible[0][0] < 0.59 < zones.feasible[0][1]
    path = solver.trace_q4(Q, 0.59)
    check_path(solver, Q, path, 0.03)
    assert not path.reached and path.reason == "boundary"
    assert path.joints[-1, 3] == zones.feasible[1][0]


def test_trace_winding():
    solver = Diana7Solver("soft")
    q = np.array(
        [
            2.09305859,
            0.60329647,
            -1.31924131,
            -2.85576598,
            3.90683347,
            1.18161232,
            3.55522414,
        ]
    )
    path = solver.trace_q4(q, solver.upper_position_limits[3])
    check_path(solver, q, path, 0.03)
    assert path.reason == "winding"
    assert solver.upper_position_limits[4] - path.joints[-1, 4] < 1e-4


def test_trace_limits():
    solver = Diana7Solver()
    assert solver.trace_q4(Q, Q[3]).reached
    path = solver.trace_q4(Q, 0.7, max_points=2)
    assert path.reason == "budget"
    np.testing.assert_array_equal(path.joints, Q[None])
    for kw in [{"max_points": 1}, {"max_joint_step": 0}, {"tolerance": np.nan}]:
        with pytest.raises(ValueError):
            solver.trace_q4(Q, 0.7, **kw)
    with pytest.raises(ValueError):
        solver.trace_q4(Q, np.inf)
    with pytest.raises(ValueError):
        solver.trace_q4(Q + 10, 0.0)


@pytest.mark.parametrize(
    "q",
    [
        [-0.54, 1e-7, 0.95, 2.36, -1.2, -1.02, 0.92],
        [-1.44, 1.33, 0.58, 2.28, 1e-7, -1.38, -0.38],
    ],
)
def test_interval_shoulder_lock_at_fold(q, monkeypatch):
    solver = Diana7Solver()
    lower, upper = (
        solver.lower_position_limits.copy(),
        solver.upper_position_limits.copy(),
    )
    lower[0] = upper[0] = q[0]
    solver.set_position_limits(lower, upper)
    target = solver.get_fk(q)
    monkeypatch.setattr(solver, "_correct", None)
    ok, x = solver.get_ik(target, np.zeros(7), search_mode="interval")
    assert ok and x[0] == q[0]
    np.testing.assert_allclose(solver.get_fk(x), target, atol=1.1e-8, rtol=0)


def test_batch_at_geometric_endpoint():
    """A one-ulp change in the discriminant is magnified at this double root."""
    solver = Diana7Solver()
    q = np.array([-0.479, -1.534, 0.924, 1.242, -2.394, 0.819, -0.344])
    target = solver.get_fk(q)
    right = solver.get_q4_intervals(target)[-1][1]
    config = Diana7Configuration(-1, -1, -1, right)
    ok, x = solver.solve_configuration(target, config, q)
    mask, rows = solver.solve_configurations(target, [config] * 3, q)
    assert ok and mask.all()
    np.testing.assert_allclose(rows - x, 0, atol=1e-11)


@pytest.mark.parametrize("mode", ["default", "soft"])
def test_sweep_matches_both_directions(mode, monkeypatch):
    solver = Diana7Solver(mode)
    lo, hi = solver.lower_position_limits, solver.upper_position_limits
    q = (
        Q
        if mode == "default"
        else np.array(
            [
                2.09305859,
                0.60329647,
                -1.31924131,
                -2.85576598,
                3.90683347,
                1.18161232,
                3.55522414,
            ]
        )
    )
    left, right = (solver.trace_q4(q, end) for end in [lo[3], hi[3]])
    monkeypatch.setattr(solver, "get_feasible_q4_intervals", None)
    sweep = solver.get_q4_sweep(q)
    assert sweep.signs == solver.get_configuration(q).signs
    assert sweep.intervals == solver.get_all_feasible_q4_intervals(solver.get_fk(q))
    assert sweep.lower_reason == left.reason and sweep.upper_reason == right.reason
    np.testing.assert_array_equal(sweep.joints[sweep.index :: -1], left.joints)
    np.testing.assert_array_equal(sweep.joints[sweep.index :], right.joints)
    assert np.all(np.diff(sweep.joints[:, 3]) > 0)


def test_short_motion_checks_local_bounds(monkeypatch):
    solver = Diana7Solver()
    monkeypatch.setattr(solver, "get_feasible_q4_intervals", None)
    path = solver.trace_q4(Q, Q[3] - 0.0001)
    assert path.reached and len(path.joints) == 2
    check_path(solver, Q, path, 0.03)


def test_sweep_budget_and_singularity():
    solver = Diana7Solver()
    path = solver.get_q4_sweep(Q, max_points=2)
    assert path.lower_reason == path.upper_reason == "budget"
    assert path.index == 0
    np.testing.assert_array_equal(path.joints, Q[None])
    q = Q.copy()
    q[1] = 0
    path = solver.get_q4_sweep(q)
    assert path.lower_reason == path.upper_reason == "uncertain"
    np.testing.assert_array_equal(path.joints, q[None])


@pytest.mark.parametrize("q2", [0.0, 1.0e-9, -np.pi])
def test_shoulder_pole_stays_batched(q2, monkeypatch):
    solver = Diana7Solver()
    q = np.array([0.2, q2, -0.7, 1.2, 0.6, 0.32, 0.4])
    solver.set_position_limits(
        np.minimum(solver.lower_position_limits, q), solver.upper_position_limits
    )
    solver.set_ik_nearst_weight([2, 1, 0.5, 1, 1, 1, 1])
    seed = np.array([-4.1, -0.3, 0.1, 0.0, 0.0, 0.25, 0.4])
    t = solver.get_fk(q)
    config = solver.get_configuration(q)
    configs = [
        replace(config, shoulder=sign, redundancy=q[3] + offset)
        for sign in (-1, 1)
        for offset in (0.0, -1e-10, 1e-10, 0.02, 0.0)
    ]
    expected = [solver.solve_configuration(t, c, seed) for c in configs]
    monkeypatch.setattr(solver, "solve_configuration", None)
    mask, rows = solver.solve_configurations(t, configs, seed)
    assert mask.any()
    np.testing.assert_array_equal(mask, [ok for ok, _ in expected])
    np.testing.assert_allclose(
        rows[mask], [row for ok, row in expected if ok], rtol=0, atol=1e-12
    )
