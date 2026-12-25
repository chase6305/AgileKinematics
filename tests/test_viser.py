import numpy as np
import pytest

from diana_7_solver import Diana7Solver

viser = pytest.importorskip("viser")
from diana_viser import MODES, Lab


@pytest.mark.parametrize("method", ["continuous", "analytical", "closed_form"])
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
        )
        assert lab.search_mode == method
        lab.update(0, 30.0)
        assert lab.q[0] == pytest.approx(np.pi / 6)
        t = lab.target.copy()
        t[0, 3] += 0.01
        lab.update("drag", t)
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
        for joint in (3, 4):
            lab.mode.value = MODES[f"j{joint + 1}"]
            lab.update("mode", None)
            angle = lab.q[joint] + 0.001
            lab.update(joint, np.degrees(angle))
            assert lab.q[joint] == pytest.approx(angle)
            np.testing.assert_allclose(solver.get_fk(lab.q), t, atol=2e-8)
        lab.mode.value = MODES["trajectory"]
        lab.update("mode", None)
        for _ in range(80):
            lab.update("tick", 0.1)
            np.testing.assert_allclose(solver.get_fk(lab.q), lab.target, atol=1e-8)
        np.testing.assert_allclose(lab.target, t, atol=3e-8)
    finally:
        server.stop()
