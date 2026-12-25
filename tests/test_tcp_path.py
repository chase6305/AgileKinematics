"""Cartesian waypoint tracking, closure and partial path semantics."""

import numpy as np
import pytest

from diana_7_solver import Diana7Solver

Q = np.array([0.3, -0.55, 0.72, 1.13, -0.68, 0.87, -0.25])


@pytest.mark.parametrize("mode", ["nearest", "continuous", "closed_form"])
def test_closed_waypoints_return_to_input_joints(mode):
    solver = Diana7Solver()
    phase = np.arange(1, 49)[:, None] * (2 * np.pi / 48)
    delta = np.arange(7) * 0.53
    frequency = [2, 3, 1, 2, 1, 3, 1]
    amplitude = [0.07, 0.11, 0.18, 0.12, 0.16, 0.08, 0.26]
    targets = solver.get_fk(
        Q + amplitude * (np.sin(phase * frequency + delta) - np.sin(delta))
    )
    path = solver.trace_tcp(Q, targets, close_loop=True, search_mode=mode)
    assert path.reached and path.joints.shape == (49, 7)
    np.testing.assert_array_equal(path.joints[0], Q)
    np.testing.assert_array_equal(path.joints[-1], Q)
    assert np.max(abs(np.diff(path.joints, axis=0))) <= 0.1
    assert np.all(path.joints >= solver.lower_position_limits)
    assert np.all(path.joints <= solver.upper_position_limits)
    np.testing.assert_allclose(
        solver.get_fk(path.joints[1:]), targets, atol=1.1e-8, rtol=0
    )


def test_unreachable_or_excessive_step_stops_before_failed_waypoint():
    solver = Diana7Solver()
    targets = solver.get_fk(np.stack([Q, Q + 0.01, Q]))
    path = solver.trace_tcp(Q, targets, max_joint_step=1e-5)
    assert path.reason == "step" and not path.reached
    assert len(path.joints) == 2
    targets[1, 0, 3] = 10
    path = solver.trace_tcp(Q, targets, close_loop=True)
    assert path.reason == "ik" and len(path.joints) == 2
    np.testing.assert_allclose(solver.get_fk(path.joints[1:]), targets[:1], atol=1e-8)


def test_close_does_not_bypass_final_step_guard(monkeypatch):
    solver = Diana7Solver()
    q = Q.copy()
    q[1] = 0
    other = q.copy()
    other[[0, 2]] += [0.07, -0.07]
    far = q.copy()
    far[[0, 2]] += [0.14, -0.14]
    # All three postures have identical TCP. Even then closure must check
    # the distance back to the initial physical joint vector.
    rows = iter([other, far])
    monkeypatch.setattr(solver, "get_ik", lambda *a, **kw: (True, next(rows)))
    path = solver.trace_tcp(q, solver.get_fk([other, far, q]), close_loop=True)
    assert path.reason == "step"
    np.testing.assert_array_equal(path.joints, [q, other, far])


def test_invalid_tcp_path_request():
    solver = Diana7Solver()
    targets = solver.get_fk([Q + 0.001])
    with pytest.raises(ValueError, match="Closing target"):
        solver.trace_tcp(Q, targets, close_loop=True)
    with pytest.raises(ValueError, match="shape"):
        solver.trace_tcp(Q, targets[0])
    with pytest.raises(ValueError, match="search_mode"):
        solver.trace_tcp(Q, solver.get_fk([Q]), close_loop=True, search_mode="unknown")
    with pytest.raises(ValueError, match="within limits"):
        solver.trace_tcp(Q + 10, targets)
