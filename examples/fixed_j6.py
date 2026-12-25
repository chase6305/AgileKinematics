"""Reproduce both branches of docs/j6.gif. All joint angles are in radians."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diana_7_solver import Diana7Solver


def elbow_motion(solver, frames=96):
    """Return the shared TCP target and (frame, branch, joint) positions."""
    target = np.eye(4)
    target[:3, 3] = [0.945, 0.0, 0.500]
    seeds = np.deg2rad(
        [
            [3, 74, -152, 9, 151, -113.5, -2],
            [-10, 74, 116, 19, -110, -113.5, 8],
        ]
    )
    phase = np.arange(frames) * (2 * np.pi / frames)
    angles = np.deg2rad(-110.9 - 2.6 * np.cos(phase))
    joints = np.empty((frames, 2, 7))
    for i, angle in enumerate(angles):
        for j, seed in enumerate(seeds):
            ok, row = solver.solve_q6(target, angle, seed)
            if not ok or row[5] != angle:
                raise RuntimeError(f"Fixed-J6 IK failed at frame {i}, branch {j}")
            joints[i, j] = row
        seeds = joints[i]
        if seeds[0, 3] >= seeds[1, 3]:
            raise RuntimeError(f"Lost the distinct J4 roots at frame {i}")

    margin = np.minimum(
        joints - solver.lower_position_limits, solver.upper_position_limits - joints
    )
    if not np.all(margin >= 0):
        raise RuntimeError("A joint exceeded its position limits")
    np.testing.assert_allclose(
        solver.get_fk(joints.reshape(-1, 7)) - target, 0, atol=1e-10
    )
    return target, joints


if __name__ == "__main__":
    for mode in ("default", "safe"):
        solver = Diana7Solver(mode)
        target, joints = elbow_motion(solver)
        print(f"{mode}: {len(joints)} frames, TCP (m) {target[:3, 3]}")
        for label, rows in zip(
            ("Left", "Right"), joints.transpose(1, 0, 2), strict=True
        ):
            margin = np.minimum(
                rows - solver.lower_position_limits, solver.upper_position_limits - rows
            )
            _, axis = np.unravel_index(margin.argmin(), margin.shape)
            j4 = np.rad2deg(rows[:, 3])
            print(
                f"  {label:5} J4 {j4.min():.2f}° to {j4.max():.2f}°, "
                f"minimum margin {np.rad2deg(margin.min()):.2f}° on J{axis + 1}"
            )
