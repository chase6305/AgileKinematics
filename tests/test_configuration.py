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
