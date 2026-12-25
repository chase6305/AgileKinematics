"""Run with PYTHONPATH=src and a single BLAS thread."""

from time import perf_counter_ns

import numpy as np

from diana_7_solver import Diana7Solver


def benchmark(count=300):
    s = Diana7Solver()
    qs = np.random.default_rng(13).uniform(
        s.lower_position_limits, s.upper_position_limits, (count, 7)
    )
    targets = s.get_fk(qs)
    seed = np.zeros(7)
    for mode, solve in [
        ("fixed J4", lambda t, q: s.solve_q4(t, q[3], seed)),
        ("fixed J5", lambda t, q: s.solve_q5(t, q[4], seed)),
        ("fixed J6", lambda t, q: s.solve_q6(t, q[5], seed)),
        ("closed seed zero", lambda t, q: s.get_ik(t, seed, search_mode="closed_form")),
        ("closed near", lambda t, q: s.get_ik(t, q + 0.001, search_mode="closed_form")),
        ("fixed J7", lambda t, q: s.solve_q7(t, q[6], seed)),
        ("global", lambda t, q: s.get_ik(t, seed, search_mode="global")),
        ("fixed closed", lambda t, q: s.solve_q7(t, q[6], seed, analytical=True)),
        ("sampled closed", lambda t, q: s.get_ik(t, seed, search_mode="analytical")),
        ("interval", lambda t, q: s.get_ik(t, seed, search_mode="interval")),
        ("near", lambda t, q: s.get_ik(t, q + 0.001)),
    ]:
        times = []
        errors = []
        for t, q in zip(targets, qs, strict=True):
            start = perf_counter_ns()
            ok, x = solve(t, q)
            times.append((perf_counter_ns() - start) / 1e3)
            if ok:
                actual = s.get_fk(x)
                errors.append(
                    [
                        np.linalg.norm(actual[:3, 3] - t[:3, 3]),
                        np.linalg.norm(actual[:3, :3] - t[:3, :3]) / np.sqrt(2),
                    ]
                )
        print(
            mode,
            len(errors),
            count,
            "median/p95 us",
            np.percentile(times, [50, 95]).round(1),
            "max m/rad",
            np.max(errors, axis=0),
        )


if __name__ == "__main__":
    benchmark()
