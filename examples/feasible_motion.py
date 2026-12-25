"""Inspect all J4 branches, then trace one connected fixed-TCP segment."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diana_7_solver import Diana7Configuration, Diana7Solver


def main():
    solver = Diana7Solver()
    q = np.array(
        [2.279357, 1.116216, 1.943361, 0.798542, -2.641776, 2.789643, 0.711002]
    )
    target = solver.get_fk(q)
    active = solver.get_configuration(q)
    zones = solver.get_all_feasible_q4_intervals(target)
    for key, region in zones.items():
        print(
            "*" if key == active.signs else " ",
            key,
            "J4 (rad)",
            np.round(region.feasible, 6),
        )
    # Both configurations solve the same TCP on the same discrete branch.
    # The gap in J4 prevents a continuous motion to the second one.
    goals = [0.70, 0.59]
    configs = [Diana7Configuration(*active.signs, angle) for angle in goals]
    mask, rows = solver.solve_configurations(target, configs, q)
    if not mask.all():
        raise RuntimeError("Expected two valid endpoints")
    np.testing.assert_allclose(solver.get_fk(rows) - target, 0, atol=1e-10)
    for goal in goals:
        path = solver.trace_q4(q, goal, max_joint_step=0.03)
        reached = path.joints[-1, 3]
        error = np.max(abs(solver.get_fk(path.joints) - target))
        print(
            f"Goal {goal:.2f} rad, {path.reason} at {reached:.6f} rad, "
            f"{len(path.joints)} samples, max FK matrix error {error:.2g}"
        )


if __name__ == "__main__":
    main()
