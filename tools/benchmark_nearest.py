"""Compare weighted IK costs and timings on identical reachable targets.

Run from the repository root with OPENBLAS_NUM_THREADS=1 PYTHONPATH=src.
"""

import argparse
from collections import Counter
from time import perf_counter_ns

import numpy as np

from diana_7_solver import Diana7Solver


def benchmark(mode, count, seed, tolerance, budget):
    solver = Diana7Solver(mode)
    rng = np.random.default_rng(seed)
    lo, hi = solver.lower_position_limits, solver.upper_position_limits
    methods = ("global", "interval", "nearest")
    times = np.empty((count, len(methods)))
    costs = np.full_like(times, np.nan)
    gaps, cells = [], []
    stops = Counter()
    for i in range(count):
        q = rng.uniform(lo, hi)
        target = solver.get_fk(q)
        weights = rng.uniform(0.2, 1.7, 7)
        if i % 4 == 2:
            weights[rng.integers(0, 7, 3)] = 0
        solver.set_ik_nearst_weight(weights)
        start = np.zeros(7) if i % 3 == 0 else rng.uniform(lo - 2, hi + 2)
        for j, method in enumerate(methods):
            begin = perf_counter_ns()
            if method == "nearest":
                result = solver.get_nearest_ik(
                    target, start, cost_tolerance=tolerance, max_cells=budget
                )
                row = result.joints
            else:
                _, row = solver.get_ik(target, start, search_mode=method)
            times[i, j] = (perf_counter_ns() - begin) / 1e6
            if row is None:
                continue
            if not np.all((row >= lo) & (row <= hi)):
                raise AssertionError(f"{method} exceeded a joint limit at target {i}")
            np.testing.assert_allclose(solver.get_fk(row), target, atol=1.1e-8, rtol=0)
            costs[i, j] = np.linalg.norm((row - start) * weights)

        stops[result.reason] += 1
        cells.append(result.cells)
        if result.joints is not None:
            gaps.append(result.gap)
            # A known generating input and independently found solutions
            # give upper bounds even if a particular method fails.
            upper = min(np.linalg.norm((q - start) * weights), np.nanmin(costs[i]))
            if result.lower_bound > upper + 1.0e-6:
                raise AssertionError(f"Check cost bound at target {i} in {mode}")
    shared = np.isfinite(costs).all(axis=1)
    print(f"{mode}, {count} targets, {shared.sum()} solved by all methods")
    for i, method in enumerate(methods):
        median, p95 = np.percentile(times[:, i], [50, 95])
        cost = np.mean(costs[shared, i]) if shared.any() else np.nan
        print(
            f"  {method:10} {np.isfinite(costs[:, i]).sum():4} solved  "
            f"p50 {median:.3f} ms  p95 {p95:.3f} ms  mean cost {cost:.6g}"
        )
    print(f"  Stops {dict(stops)}, median cells {np.median(cells):g}")
    if gaps:
        print(f"  Max estimated gap among returned solutions {max(gaps):.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12197)
    parser.add_argument("--cost-tolerance", type=float, default=1e-4)
    parser.add_argument("--max-cells", type=int, default=32768)
    parser.add_argument(
        "--limits", choices=["default", "safe", "soft"], default="default"
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    benchmark(args.limits, args.count, args.seed, args.cost_tolerance, args.max_cells)
