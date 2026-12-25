import numpy as np
import pytest

from diana_7_solver import Diana7Solver

viser = pytest.importorskip("viser")
from diana_viser import CIRCLE_HOME, MODES, Lab


@pytest.mark.parametrize(
    "method", ["continuous", "analytical", "closed_form", "interval", "nearest"]
)
def test_lab(method):
    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        solver = Diana7Solver()
        lab = Lab(
            server,
            solver,
            "interactive",
            method == "analytical",
            closed_form=method == "closed_form",
            interval=method == "interval",
            nearest=method == "nearest",
        )
        assert lab.search_mode == method
        lab.update(0, 30.0)
        assert lab.q[0] == pytest.approx(np.pi / 6)
        t = lab.target.copy()
        t[0, 3] += 0.01
        lab.update("drag", t)
        if method == "nearest":
            assert "gap" in lab.metrics.content
        np.testing.assert_allclose(solver.get_fk(lab.q), t, atol=1e-8)
        old = lab.q.copy()
        lab.update("drag", np.eye(4) + np.diag([10.0], 3))
        np.testing.assert_array_equal(lab.q, old)
        assert "No solution" in lab.metrics.content
        lab.mode.value = MODES["j7"]
        lab.update("mode", None)
        lab.update(6, -10.0)
        assert lab.q[6] == pytest.approx(np.radians(-10))
        np.testing.assert_allclose(solver.get_fk(lab.q), t, atol=2e-8)
        for joint in (3, 4, 5):
            lab.mode.value = MODES[f"j{joint + 1}"]
            lab.update("mode", None)
            angle = lab.q[joint] + 0.001
            lab.update(joint, np.degrees(angle))
            assert lab.q[joint] == pytest.approx(angle)
            np.testing.assert_allclose(solver.get_fk(lab.q), t, atol=2e-8)
        lab.mode.value = MODES["trajectory"]
        lab.update("mode", None)
        start = lab.q.copy()
        np.testing.assert_array_equal(start, CIRCLE_HOME)
        t = solver.get_fk(start)
        center = t[:2, 3] - [0.2, 0]
        for _ in range(80):
            lab.update("tick", 0.1)
            frames = solver.get_all_fk_mat(lab.q)
            flange = frames[6]
            np.testing.assert_allclose(frames[-1], lab.target, atol=1e-8)
            np.testing.assert_allclose(flange[:3, 2], [0, 0, 1], atol=1e-8)
            xy = flange[:2, 3]
            assert np.linalg.norm(xy - center) == pytest.approx(0.2)
            outward = xy - frames[5][:2, 3]
            assert outward @ xy > 0.98 * np.linalg.norm(outward) * np.linalg.norm(xy)
        np.testing.assert_allclose(lab.target, t, atol=3e-8)
        np.testing.assert_allclose(lab.q, start, atol=1.0e-9)
    finally:
        server.stop()


def test_interval_playback(monkeypatch):
    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        solver = Diana7Solver()
        lab = Lab(server, solver, "intervals")
        assert lab.chart.visible and "▶ ++−" in lab.chart.content
        assert lab.play.visible and not lab.play.disabled
        assert all(slider.disabled for slider in lab.sliders)
        assert not lab.control.visible
        monkeypatch.setattr(solver, "trace_q4", None)
        monkeypatch.setattr(solver, "get_q4_sweep", None)
        monkeypatch.setattr(solver, "get_all_feasible_q4_intervals", None)
        original = lab.q.copy()
        for _ in range(2 * (len(lab.travel) - 1)):
            before = lab.q.copy()
            lab.update("tick", 1 / 30)
            assert np.max(abs(lab.q - before)) <= 0.03
            np.testing.assert_allclose(solver.get_fk(lab.q), lab.target, atol=1e-10)
        np.testing.assert_array_equal(lab.q, original)
        assert lab.scrub.visible and lab.scrub.max == len(lab.travel) - 1
        lab.play.value = True
        lab.update("scrub", len(lab.travel))
        assert not lab.play.value
        np.testing.assert_array_equal(lab.q, lab.travel[-1])
        lab.update("scrub", 0)
        np.testing.assert_array_equal(lab.q, lab.travel[0])
        lab.mode.value = MODES["trajectory"]
        lab.update("mode", None)
        assert not lab.chart.visible and lab.play.visible
        original = lab.q.copy()
        lab.play.value = True
        monkeypatch.setattr(solver, "get_ik", lambda *args, **kwargs: (False, None))
        lab.update("tick", 1 / 30)
        assert lab.phase == 0 and not lab.play.value
        np.testing.assert_array_equal(lab.q, original)
        monkeypatch.setattr(
            solver, "get_ik", lambda *args, **kwargs: (True, original + 0.2)
        )
        lab.play.value = True
        lab.update("tick", 1 / 30)
        assert lab.phase == 0 and not lab.play.value
        assert "Joint step" in lab.metrics.content
        np.testing.assert_array_equal(lab.q, original)
    finally:
        server.stop()


def test_manual_wrist_jump_guard():
    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        solver = Diana7Solver("soft")
        lab = Lab(server, solver, "intervals")
        lab.mode.value = MODES["j6"]
        lab.update("mode", None)
        seed = lab.q.copy()
        angle = np.degrees(seed[5] + 0.044)
        assert lab.hold_jumps.visible and lab.hold_jumps.value
        lab.update(5, angle)
        np.testing.assert_array_equal(lab.q, seed)
        assert "Joint step exceeds" in lab.metrics.content
        lab.hold_jumps.value = False
        lab.update(5, angle)
        assert np.max(abs(lab.q - seed)) > np.pi / 6
        np.testing.assert_allclose(
            solver.get_fk(lab.q), lab.target, atol=1.0e-10, rtol=0
        )
    finally:
        server.stop()


@pytest.mark.parametrize("joint", [4, 5])
def test_wrist_reset_allows_both_directions(joint):
    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        solver = Diana7Solver()
        lab = Lab(server, solver, f"j{joint + 1}")
        start = lab.q.copy()
        for value in [start[joint] + 0.01, start[joint] - 0.01]:
            lab.update(joint, np.degrees(value))
            assert lab.q[joint] == pytest.approx(value)
            np.testing.assert_allclose(solver.get_fk(lab.q), lab.target, atol=1e-9)
    finally:
        server.stop()


def test_busy_events_dont_starve_frames(monkeypatch):
    """A 100 Hz event stream should allow 30 clocks per simulated second."""
    from types import SimpleNamespace

    import diana_viser

    now = 0.0
    ticks = []

    class Complete(Exception):
        pass

    def get(timeout):
        nonlocal now
        if now >= 1.001:
            raise Complete
        if timeout < 0.01:
            now += timeout
            raise diana_viser.Empty
        now += 0.01
        return "unrelated", None

    def update(key, value):
        nonlocal now
        if key == "tick":
            ticks.append(value)
            now += 0.007  # simulated inverse kinematics and scene update

    monkeypatch.setattr(diana_viser, "time", SimpleNamespace(monotonic=lambda: now))
    lab = SimpleNamespace(
        play=SimpleNamespace(value=True), events=SimpleNamespace(get=get), update=update
    )
    with pytest.raises(Complete):
        Lab.run(lab)
    assert len(ticks) == 30
    assert sum(ticks) == pytest.approx(1.0)


def test_coalescing_respects_mode_boundaries():
    from queue import Empty

    from diana_viser import _Events

    events = _Events()
    for i in range(100):
        events.put(("drag", i))
    events.put(("reset", None))
    events.put(("drag", 200))
    events.put(("scrub", 1))
    events.put(("scrub", 3))
    assert [events.get(0) for _ in range(4)] == [
        ("drag", 99),
        ("reset", None),
        ("drag", 200),
        ("scrub", 3),
    ]
    with pytest.raises(Empty):
        events.get(0)
