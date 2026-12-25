"""Eight different joint vectors for one Diana 7 flange pose and one J4."""

import sys
from itertools import product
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
    print("J4 geometric intervals (rad)", solver.get_q4_intervals(target))
    print("Original", solver.get_configuration(q))
    print("Shoulder / Root / Wrist    J1 ... J7 (rad)")
    for signs in product((-1, 1), repeat=3):
        config = Diana7Configuration(*signs, redundancy=q[3])
        ok, x = solver.solve_configuration(target, config, np.zeros(7))
        if not ok:
            raise RuntimeError(f"Missing expected branch {config}")
        np.testing.assert_allclose(solver.get_fk(x), target, atol=1e-12, rtol=0)
        print(" / ".join(f"{sign:+d}" for sign in signs), np.round(x, 5))


if __name__ == "__main__":
    main()
