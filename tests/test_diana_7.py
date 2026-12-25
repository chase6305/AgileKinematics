import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from diana_7_solver import Diana7Solver


def pose(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    t[:3, 3] = xyz
    return t


def reference_fk(path, q):
    # Follow the URDF by parent link, independently applying each local axis.
    link = "base_link"
    model = ET.parse(path)
    t = np.eye(4)
    frames = []
    while link != "ee_link":
        j = next(
            j for j in model.findall("joint") if j.find("parent").get("link") == link
        )
        origin = j.find("origin")
        t = t @ pose(*(np.fromstring(origin.get(k), sep=" ") for k in ("xyz", "rpy")))
        if j.get("type") == "revolute":
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            t[:3, :3] = (
                t[:3, :3] @ Rotation.from_rotvec(axis * q[len(frames)]).as_matrix()
            )
        frames.append(t)
        link = j.find("child").get("link")
    return np.stack(frames)


@pytest.fixture
def solver():
    s = Diana7Solver()
    s.world_to_base = pose([0.3, 0.2, -0.1], [0.2, -0.4, 0.5])
    s.set_tcp(pose([0.03, 0.04, 0.1], [0.5, 0.1, -0.3]))
    return s


Q = np.array([0.3, -0.5, 0.7, 1.0, -0.4, 0.8, -0.2])


def test_fk(solver):
    qs = np.stack(
        [Q, np.zeros(7), solver.lower_position_limits, solver.upper_position_limits]
    )
    expected = np.stack(
        [solver.world_to_base @ reference_fk(solver.urdf_path, q) for q in qs]
    )
    expected[:, 7] = expected[:, 7] @ solver.get_tcp()
    np.testing.assert_allclose(solver.get_all_fk_mat(qs), expected, atol=1e-13)
    np.testing.assert_allclose(solver.get_all_fk_mat(Q), expected[0], atol=1e-13)
    for i in range(-1, 7):
        np.testing.assert_allclose(
            solver.get_fk(qs[::-1], i), expected[::-1, i], atol=1e-13
        )
    assert solver.get_fk(qs[:0]).shape == (0, 4, 4)


def test_differential(solver):
    eps = 1e-6
    a, b = [solver.get_fk(Q + sign * eps * np.eye(7)) for sign in [1, -1]]
    omega = Rotation.from_matrix(
        a[:, :3, :3] @ b[:, :3, :3].transpose(0, 2, 1)
    ).as_rotvec()
    j = solver.get_jacobian(Q)
    np.testing.assert_allclose(
        j, np.column_stack((a[:, :3, 3] - b[:, :3, 3], omega)).T / (2 * eps), atol=1e-9
    )
    np.testing.assert_allclose(j @ solver.get_null_space_velocity(Q, Q), 0, atol=1e-12)
    np.testing.assert_allclose(j @ solver.get_null_space_direction(Q), 0, atol=1e-12)


@pytest.mark.parametrize("mode", ["default", "safe", "soft"])
def test_round_trip(mode):
    s = Diana7Solver(mode)
    lo, hi = s.lower_position_limits, s.upper_position_limits
    assert (lo[3] < 0) == (mode == "soft")
    qs = np.random.default_rng(42).uniform(lo, hi, (32, 7))
    for q, t in zip(qs, s.get_fk(qs), strict=True):
        for fixed in [False, True]:
            ok, x = (
                s.solve_q7(t, q[6], np.zeros(7))
                if fixed
                else s.get_ik(t, np.zeros(7), search_mode="global")
            )
            assert ok and np.all((lo <= x) & (x <= hi))
            if fixed:
                assert x[6] == pytest.approx(q[6], abs=1e-13)
            np.testing.assert_allclose(s.get_fk(x), t, atol=1.1e-8, rtol=0)


def test_continuity_and_limits(solver):
    target = solver.get_fk(Q)
    ok, x = solver.get_ik(target, Q + 0.001)
    assert ok and np.linalg.norm(x - Q) < 0.01
    np.testing.assert_allclose(solver.get_fk(x), target, atol=1.1e-8, rtol=0)
    for q in (np.zeros(7), solver.upper_position_limits, solver.lower_position_limits):
        np.testing.assert_array_equal(solver.get_ik(solver.get_fk(q), q)[1], q)
    solver.set_position_limits(Q, Q)
    assert solver.get_ik(np.eye(4), Q) == (False, None)
    assert solver.solve_q7(target, 0, Q) == (False, None)


def test_narrow_interval(solver):
    target = solver.get_fk(
        [
            -2.97244959,
            -1.56758694,
            2.03366332,
            0.26176208,
            -2.07928855,
            -1.22667868,
            0.68101414,
        ]
    )
    ok, x = solver.get_ik(target, np.zeros(7), search_mode="global")
    assert ok
    np.testing.assert_allclose(solver.get_fk(x), target, atol=1.1e-8, rtol=0)


def test_invalid(solver):
    assert solver.get_ik(pose([10, 0, 0], [0, 0, 0]), Q) == (False, None)
    with pytest.raises(ValueError):
        solver.get_ik(np.diag([-1, 1, 1, 1]), Q)
    with pytest.raises(ValueError):
        solver.get_ik(np.eye(4), Q, num_samples=1)
    with pytest.raises(ValueError):
        solver.get_fk([np.nan] * 7)
    with pytest.raises(ValueError):
        solver.set_tcp(np.zeros((4, 4)))


@pytest.mark.parametrize("geometry", ["nominal", "urdf"])
def test_closed_form_no_iteration(monkeypatch, geometry):
    def forbidden(*args, **kwargs):
        pytest.fail("analytical IK invoked a numerical solver")

    solver = Diana7Solver(geometry=geometry)
    solver.world_to_base = pose([0.1, 0.2, 0.3], [0.2, 0.3, -0.1])
    solver.set_tcp(pose([0.1, 0, 0.01], [0.3, -0.1, 0.2]))
    monkeypatch.setattr(solver, "_correct", forbidden)
    for method in ("eigvals", "solve", "lstsq", "pinv"):
        monkeypatch.setattr(np.linalg, method, forbidden)
    rng = np.random.default_rng(13)
    qs = rng.uniform(
        solver.lower_position_limits, solver.upper_position_limits, (64, 7)
    )
    qs[:16, 1] = 0
    for q, t in zip(qs, solver.get_fk(qs), strict=True):
        for fixed in [True, False]:
            ok, x = (
                solver.solve_q7(t, q[-1], np.zeros(7), analytical=True)
                if fixed
                else solver.get_ik(t, np.zeros(7), search_mode="analytical")
            )
            assert ok
            if fixed:
                assert x[-1] == q[-1]
            np.testing.assert_allclose(solver.get_fk(x), t, atol=1.1e-8, rtol=0)
    t = solver.get_fk(Q)
    solver.set_position_limits(np.zeros(7), np.zeros(7))
    assert solver.solve_q7(t, 0, np.zeros(7), analytical=True) == (False, None)
    assert solver.get_ik(t, np.zeros(7), search_mode="analytical") == (False, None)


def test_shoulder_split():
    s = Diana7Solver(geometry="nominal")
    q = Q.copy()
    q[1] = 0
    seed = q.copy()
    seed[[0, 2]] = 0.0
    s.set_ik_nearst_weight([2, 1, 1, 1, 1, 1, 1])
    ok, x = s.solve_q7(s.get_fk(q), q[-1], seed, analytical=True)
    assert ok
    np.testing.assert_allclose(x[:3], [0.2, 0, 0.8], atol=1e-9)


@pytest.mark.parametrize("mode", ["default", "safe", "soft"])
def test_urdf_matches_nominal(mode):
    s = Diana7Solver(mode, geometry="nominal")
    urdf = Diana7Solver(mode)
    np.testing.assert_allclose(urdf._origins, s._origins, atol=2e-16, rtol=0)
    expected = np.diag([-1.0, 1.0, -1.0, 1.0])
    expected[:3, 3] = [-0.087, 0, 1.3165]
    np.testing.assert_allclose(s.get_fk(np.zeros(7)), expected, atol=1e-14)
    np.testing.assert_allclose(urdf.get_fk(np.zeros(7)), expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        urdf.get_all_fk_mat(Q), s.get_all_fk_mat(Q), atol=1e-14, rtol=0
    )


def test_invalid_geometry():
    with pytest.raises(ValueError):
        Diana7Solver(geometry="unknown")


@pytest.mark.parametrize("mode", ["default", "soft"])
def test_no_grid_ik(monkeypatch, mode):
    s = Diana7Solver(mode)
    s.world_to_base = pose([0.2, 0.1, -0.3], [0.3, -0.2, 0.7])
    s.set_tcp(pose([0.12, -0.02, 0.04], [-0.4, 0.1, 0.2]))

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected sampling or iterative correction")

    monkeypatch.setattr(s, "_correct", forbidden)
    monkeypatch.setattr(np, "linspace", forbidden)
    qs = np.random.default_rng(13).uniform(
        s.lower_position_limits, s.upper_position_limits, (64, 7)
    )
    qs[:8, 4] = 0
    qs[8:16, 1] = 0
    for q, t in zip(qs, s.get_fk(qs), strict=True):
        for j, solve in [(3, s.solve_q4), (4, s.solve_q5), (5, s.solve_q6)]:
            ok, x = solve(t, q[j], np.zeros(7))
            assert ok and x[j] == q[j]
            assert np.all(
                (s.lower_position_limits <= x) & (x <= s.upper_position_limits)
            )
            np.testing.assert_allclose(s.get_fk(x), t, atol=1.1e-8, rtol=0)
        ok, x = s.get_ik(t, q + 0.001, search_mode="closed_form")
        assert ok
        np.testing.assert_allclose(s.get_fk(x), t, atol=1.1e-8, rtol=0)


def test_fixed_arm_rejections(solver):
    for j, solve in [(3, solver.solve_q4), (4, solver.solve_q5), (5, solver.solve_q6)]:
        with pytest.raises(ValueError):
            solve(np.eye(4), np.nan, Q)
        assert solve(solver.get_fk(Q), solver.upper_position_limits[j] + 0.1, Q) == (
            False,
            None,
        )
        assert solve(pose([3, 0, 0], [0, 0, 0]), Q[j], Q) == (False, None)


def test_closed_form_is_limited_to_seed_branches():
    s = Diana7Solver()
    seed = np.zeros(7)
    target = s.get_fk([1.73, 1.51, 0.24, 2.25, 3.08, -2.94, 0.62])
    assert s.get_ik(target, seed, search_mode="closed_form") == (False, None)
    ok, q = s.get_ik(target, seed, search_mode="analytical")
    assert ok
    np.testing.assert_allclose(s.get_fk(q), target, atol=1e-8)


@pytest.mark.parametrize("index", [4, 5, 6])
@pytest.mark.parametrize("side", [-1, 1])
def test_periodic_mapping_prefers_in_bounds_turn(index, side):
    s = Diana7Solver("soft")
    q = Q.copy()
    hi = s.upper_position_limits[index]
    q[index] = side * (hi + 4e-5 - 2 * np.pi)
    seed = q.copy()
    seed[index] = side * hi
    t = s.get_fk(q)
    ok, x = s.solve_configuration(t, s.get_configuration(q), seed)
    assert ok
    np.testing.assert_allclose(x, q, atol=1e-10, rtol=0)
    np.testing.assert_allclose(s.get_fk(x), t, atol=1e-12, rtol=0)


@pytest.mark.parametrize("q6", [0.0, np.arccos(-0.0122 / 0.087), np.pi, -4.8])
def test_j6_degenerate_coefficients_and_turns(q6):
    solver = Diana7Solver("soft")
    q = Q.copy()
    q[5] = q6
    target = reference_fk(solver.urdf_path, q)[-1]
    ok, x = solver.solve_q6(target, q6, np.zeros(7))
    assert ok and x[5] == q6
    np.testing.assert_allclose(solver.get_fk(x), target, atol=1e-10, rtol=0)


@pytest.mark.parametrize("mode", ["default", "safe"])
def test_j6_two_elbows(mode):
    """Check every frame in docs/j6.gif against the URDF, including the loop seam."""
    from fixed_j6 import elbow_motion

    solver = Diana7Solver(mode)
    target, rows = elbow_motion(solver)
    assert rows.shape == (96, 2, 7)
    np.testing.assert_array_equal(rows[:, 0, 5], rows[:, 1, 5])
    assert np.min(rows[:, 1, 3] - rows[:, 0, 3]) > np.deg2rad(9)

    model = ET.parse(solver.urdf_path)
    limits = [model.find(f"joint[@name='Joint{i}']/limit") for i in range(1, 8)]
    lower, upper, speed = [
        np.array([float(limit.attrib[key]) for limit in limits])
        for key in ("lower", "upper", "velocity")
    ]
    assert np.all(rows >= lower + np.deg2rad(6))
    assert np.all(rows <= upper - np.deg2rad(6))
    steps = np.roll(rows, -1, axis=0) - rows
    assert np.all(abs(steps) / 0.05 <= speed)
    for row in rows.reshape(-1, 7):
        actual = reference_fk(solver.urdf_path, row)[-1]
        np.testing.assert_allclose(actual, target, rtol=0, atol=1e-10)


def test_combined_quartics_preserve_candidates(solver):
    rng = np.random.default_rng(12345)
    for q in rng.uniform(
        solver.lower_position_limits, solver.upper_position_limits, (16, 7)
    ):
        flange = solver._flange(solver.get_fk(q))
        for seed in (q, np.zeros(7)):
            separate = np.vstack(
                (
                    solver._branches(flange, seed[6:], seed),
                    solver._branches_q5(flange, seed[4], seed),
                )
            )
            batch = solver._seed_quartics(flange, seed)
            assert batch.shape == separate.shape
            if len(batch):
                errors = np.max(abs(batch[:, None] - separate), axis=-1)
                assert np.max(np.min(errors, axis=1)) < 1.0e-11
                assert np.max(np.min(errors, axis=0)) < 1.0e-11
