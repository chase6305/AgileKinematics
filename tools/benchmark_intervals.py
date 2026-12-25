"""Compare joint-limit interval queries on the same deterministic TCP targets.

Run from the repository root with OPENBLAS_NUM_THREADS=1 PYTHONPATH=src.
"""

import argparse
from time import perf_counter_ns

import numpy as np

from diana_7_solver import Diana7Configuration, Diana7Solver
from diana_intervals import BRANCHES


def benchmark(mode, count, seed):
    solver = Diana7Solver(mode)
    poses = np.random.default_rng(seed).uniform(
        solver.lower_position_limits, solver.upper_position_limits, (count, 7)
    )
    configs = [Diana7Configuration(*signs, 0.0) for signs in BRANCHES]
    elapsed = []
    widths = []
    checks = 0
    for q, target in zip(poses, solver.get_fk(poses), strict=True):
        start = perf_counter_ns()
        separate = {
            c.signs: solver.get_feasible_q4_intervals(target, c) for c in configs
        }
        split = perf_counter_ns()
        together = solver.get_all_feasible_q4_intervals(target)
        end = perf_counter_ns()
        elapsed.append(((split - start) / 1e6, (end - split) / 1e6))
        if separate != together:
            raise AssertionError(f"Batch and individual intervals differ for {q}")
        own = together[solver.get_configuration(q).signs]
        if not any(
            l - 1e-10 <= q[3] <= r + 1e-10 for l, r in own.feasible + own.uncertain
        ):
            raise AssertionError(f"Generating configuration excluded for {q}")
        for signs, ranges in together.items():
            widths.append(sum(r - l for l, r in ranges.uncertain))
            for left, right in ranges.feasible:
                for angle in (left, (left + right) / 2, right):
                    c = Diana7Configuration(*signs, angle)
                    ok, x = solver.solve_configuration(target, c, q)
                    if not ok or np.max(abs(solver.get_fk(x) - target)) > 1.1e-8:
                        raise AssertionError(f"FK check failed for {q}, {c}")
                    checks += 1
    print(f"{mode}, {count} targets, {checks} verified endpoints and midpoints")
    for name, times in zip(
        ("eight calls", "one batch"), np.asarray(elapsed).T, strict=True
    ):
        p50, p95 = np.percentile(times, [50, 95])
        print(f"  {name:12} p50 {p50:.3f} ms  p95 {p95:.3f} ms")
    print(f"  Mean unresolved width per branch {np.mean(widths):.3g} rad")


def benchmark_configurations():
    """Compute 73 angles on all eight branches at one TCP."""
    solver = Diana7Solver()
    q = np.array(
        [2.279357, 1.116216, 1.943361, 0.798542, -2.641776, 2.789643, 0.711002]
    )
    target = solver.get_fk(q)
    (span,) = solver.get_q4_intervals(target)
    configs = [
        Diana7Configuration(*key, value)
        for key in BRANCHES
        for value in np.linspace(*span, 73)
    ]
    start = perf_counter_ns()
    scalar = [solver.solve_configuration(target, c, q) for c in configs]
    split = perf_counter_ns()
    mask, rows = solver.solve_configurations(target, configs, q)
    end = perf_counter_ns()
    np.testing.assert_array_equal(mask, [ok for ok, _ in scalar])
    np.testing.assert_allclose(
        rows[mask], [row for ok, row in scalar if ok], atol=1.0e-10, rtol=0.0
    )
    np.testing.assert_allclose(solver.get_fk(rows[mask]) - target, 0, atol=1.1e-8)
    print(f"{len(mask)} prescribed configurations at one TCP, {mask.sum()} valid")
    print(
        f"  Individual {(split - start) / 1.0e6:.3f} ms, batch {(end - split) / 1.0e6:.3f} ms"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=111)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    for limits in ("default", "soft"):
        benchmark(limits, args.count, args.seed)
    benchmark_configurations()
