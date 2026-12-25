"""Weighted nearest-solution search over Diana 7 analytical branches."""

from dataclasses import dataclass

import numpy as np

from _diana_geometry import _rotation, _shoulder_pair, _shoulder_phase
from diana_intervals import _EPS, BRANCHES, _angle_radius, _enclose, _wrist_bounds


@dataclass(frozen=True)
class _FreeAxis:
    """A point-like J4 component with a free J5 or J7."""

    axis: int
    q4: float
    halfwidth: float
    angles: tuple
    errors: tuple

    def bounds(self, q, h):
        angles = [np.full_like(q, t) for t in self.angles]
        errors = [np.full_like(q, e) for e in self.errors]
        slopes = [np.zeros_like(q)] * 3
        i = self.axis - 4
        angles[i] = q
        radii = errors.copy()
        radii[i] = slopes[i] = h
        yes = np.ones(q.shape, dtype=bool)
        return (
            yes,
            yes.copy(),
            ~yes,
            angles,
            radii,
            slopes,
            sum(errors) + self.halfwidth,
            errors,
        )

    def candidates(self, s, flange, seed, q):
        q5, q6, q7 = (np.full_like(q, t) for t in self.angles)
        if self.axis == 4:
            q5 = q
        else:
            q7 = q
        r = s._origins[:, :3, :3]
        r5 = flange[:3, :3] @ _rotation(2, -q7) @ r[6].T @ _rotation(2, -q6) @ r[5].T
        return s._shoulder_branches(r5, np.full_like(q, self.q4), q5, q6, q7, seed)


def _free_axis(s, flange, left, right):
    """Enclose the two remaining wrist angles throughout a tiny J4 span."""
    q4 = (left + right) / 2
    h = (right - left) / 2 + _EPS
    x, y, A, B, C, k = s._wrist_circle(flange, q4)
    rho = np.hypot(x, y)
    p = s._origins[:, :3, 3]
    da = np.hypot(p[3, 0], p[2, 1]) * h + _EPS
    _, fc, fs = s._factors
    dc = np.hypot(fc, fs / 2) * h / (2 * p[6, 0]) + _EPS
    if abs(A) < 1e-12 and rho > 1e-12:
        # X and V can vary by |A| at most, independently of J5.
        axis = 4
        X, U = 0.0, C
        dx = abs(A) + da
        du = dc + abs(k) * dx
        q5 = d5 = 0.0
        q7 = np.arctan2(0, U) - np.arctan2(y, x)
        d7 = _angle_radius(abs(U), np.hypot(du, dx))
    elif rho < 1e-12 and abs(A) > da + rho and abs(C) > dc + rho:
        # U and V lie in [-rho,rho]. The sign of C/k fixes cos(J5)'s sign.
        axis = 6
        q5 = 0.0 if C * k * A > 0 else np.pi
        d5 = np.arcsin(rho / (abs(A) - da)) + _EPS
        X, U = A * np.cos(q5), 0.0
        dx, du = da + abs(A) * d5, rho + _EPS
        q7 = d7 = 0.0
    else:
        return None
    z = flange[:3, 2] @ (flange[:3, 3] - p[0]) - p[6, 1]
    u, v = -X - p[5, 0], U - p[6, 0]
    q6 = np.arctan2(B, u) - np.arctan2(z, v)
    d6 = _angle_radius(np.hypot(u, B), np.hypot(dx, da))
    d6 += _angle_radius(np.hypot(v, z), du)
    return _FreeAxis(axis, q4, h, (q5, q6, q7), (d5, d6, d7))


def _classify(s, flange, branch, lo, hi, *, seed, axis=3, fixed=None):
    """Distance bound and a trial angle for every active cell."""
    shoulder, root_sign, wrist = branch
    q = (lo + hi) / 2
    h = (hi - lo) / 2
    if axis == 3:
        wrist = _wrist_bounds(s, flange, q, h, root_sign, wrist)
    else:
        wrist = fixed.bounds(q, h)
        q, h = np.full_like(q, fixed.q4), np.full_like(q, fixed.halfwidth)
    possible, centers, bounds, tangent, errors, pole, matrix, delta = _enclose(
        s, flange, shoulder, q, h, wrist, optimize=True, free=axis != 3
    )
    lb, trial, distances = _cost_bound(
        s, seed, centers, bounds, lo, hi, tangent, errors, axis
    )
    # Near a pole J1 and J3 can vary freely in opposite directions,
    # but their sum (or difference) still has a well-defined bearing.
    if pole.any():
        phase, sign = _shoulder_phase(matrix[pole])
        radius = _angle_radius(1 + abs(matrix[pole, 2, 2]), 2 * delta[pole])
        weights = s.ik_nearst_weight
        q1, q3, valid = _shoulder_pair(
            s.lower_position_limits,
            s.upper_position_limits,
            weights,
            seed,
            phase,
            sign,
            radius,
        )
        pair = np.hypot((q1 - seed[0]) * weights[0], (q3 - seed[2]) * weights[2])
        other = distances[pole] * weights
        other[:, [0, 2]] = 0
        joint_bound = np.hypot(pair.min(axis=1), np.linalg.norm(other, axis=1))
        lb[pole] = np.maximum(lb[pole], np.where(valid, joint_bound, 0))
    return possible, lb, trial


def _cost_bound(s, seed, centers, radii, lo, hi, tangent, errors, axis):
    """Relax the coupled joints to independent intervals on legal turns."""
    lower, upper = s.lower_position_limits, s.upper_position_limits
    tau = 2 * np.pi
    radii = radii + 2 * _EPS
    first = np.ceil((lower - centers - radii) / tau)
    last = np.floor((upper - centers + radii) / tau)
    k = np.clip(np.rint((seed - centers) / tau), first, last)
    distances = abs(centers + tau * k - seed) - radii
    # Leave any numerically ambiguous turns to the feasibility check.
    distances[first > last] = 0.0
    distances = np.maximum(distances, abs(seed - np.clip(seed, lower, upper)))
    # The active coordinate parameterizes the physical angle directly.
    distances[:, axis] = abs(seed[axis] - np.clip(seed[axis], lo, hi))
    weights = s.ik_nearst_weight
    box = np.linalg.norm(distances * weights, axis=1)
    # The same normalized parameter offset u in [-1,1] drives all seven angles.
    # Project the seed onto that weighted segment and allow for the Taylor
    # errors. Use independent bounds for coordinates whose turn can change.
    offset = centers + tau * k - seed
    offset[:, axis] = centers[:, axis] - seed[axis]
    stable = ((first == last) | (abs(offset) + radii < np.pi)) & (errors < radii)
    stable[:, axis] = True
    errors[:, axis] = 0
    a = weights * np.where(stable, offset, distances)
    b = weights * np.where(stable, tangent, 0.0)
    penalty = np.linalg.norm(weights * np.where(stable, errors + 2 * _EPS, 0.0), axis=1)
    u = np.clip(
        -np.sum(a * b, axis=1) / np.maximum(np.sum(b * b, axis=1), 1.0e-100), -1, 1
    )
    line = np.linalg.norm(a + u[:, None] * b, axis=1) - penalty
    return (
        np.maximum(box, line),
        np.clip(centers[:, axis] + u * tangent[:, axis], lo, hi),
        distances,
    )


@dataclass(frozen=True)
class NearestIK:
    """Best verified joint vector and a numerical bound on the remaining cost gap."""

    joints: np.ndarray | None
    cost: float
    lower_bound: float
    cells: int
    reason: str

    @property
    def gap(self):
        return self.cost - self.lower_bound if self.joints is not None else np.inf

    @property
    def converged(self):
        return self.reason == "tolerance"


def nearest_ik(s, target, seed, cost_tolerance, max_cells, angle_tolerance):
    """Bound the weighted distance over all J4 branches by adaptive subdivision."""
    for name, value in (
        ("cost_tolerance", cost_tolerance),
        ("angle_tolerance", angle_tolerance),
    ):
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if (
        isinstance(max_cells, bool)
        or not isinstance(max_cells, (int, np.integer))
        or max_cells < 1
    ):
        raise ValueError("max_cells must be a positive integer")
    weights = s.ik_nearst_weight
    lower, upper = s.lower_position_limits, s.upper_position_limits
    floor = float(np.linalg.norm((seed - np.clip(seed, lower, upper)) * weights))
    # An incumbent also protects narrow or isolated contact solutions that
    # midpoint probes alone might miss.
    ok, best = s.get_ik(target, seed, search_mode="closed_form")
    flange = s._flange(target)
    if not ok or np.min(upper - lower) <= 1e-5:
        success, trial = s._interval_ik(target, flange, seed)
        if success and (
            not ok
            or np.linalg.norm((trial - seed) * weights)
            < np.linalg.norm((best - seed) * weights)
        ):
            ok, best = True, trial
    cost = float(np.linalg.norm((best - seed) * weights)) if ok else np.inf
    if cost - floor <= cost_tolerance:
        return NearestIK(best, cost, min(cost, floor), 0, "tolerance")
    spans = s._geometric_intervals(flange)
    if not spans:
        return NearestIK(
            best, cost, floor if ok else np.inf, 0, "resolution" if ok else "empty"
        )
    regular, domains = [], []
    for left, right in spans:
        free = _free_axis(s, flange, left, right) if right - left < 1e-10 else None
        if free is None:
            regular.append((left, right))
        else:
            domains.append((free, [(lower[free.axis], upper[free.axis])]))
            # Include contact solutions at analytically known shoulder cuts.
            success, row = s.solve_q4(target, free.q4, seed)
            if success and np.linalg.norm((row - seed) * weights) < cost:
                best, cost = row, float(np.linalg.norm((row - seed) * weights))
    if regular:
        domains.append((None, regular))
    bound, cells, reason = np.inf, 0, "empty"
    for index, (fixed, spans) in enumerate(domains):
        result = _refine(
            s,
            target,
            flange,
            seed,
            fixed,
            spans,
            best,
            cost,
            floor,
            cost_tolerance,
            max_cells - cells,
            angle_tolerance,
        )
        best, cost = result.joints, result.cost
        cells += result.cells
        bound = min(bound, result.lower_bound)
        if result.reason == "budget":
            reason = "budget"
            if index + 1 < len(domains):
                bound = floor
            break
        if result.reason == "resolution":
            reason = "resolution"
    if best is not None and cost - bound <= cost_tolerance:
        reason = "tolerance"
    return NearestIK(best, cost, bound, cells, reason)


def _refine(
    s,
    target,
    flange,
    seed,
    fixed,
    spans,
    best,
    cost,
    floor,
    cost_tolerance,
    max_cells,
    angle_tolerance,
):
    weights = s.ik_nearst_weight
    axis = fixed.axis if fixed else 3
    branches = ((1, 0, 0), (-1, 0, 0)) if fixed else BRANCHES
    lo, hi = np.tile(spans, (len(branches), 1)).T
    signs = np.repeat(np.asarray(branches), len(spans), axis=0)
    if best is not None and weights[axis] > 0:
        # The active joint contribution alone cannot exceed the best known cost.
        radius = cost / weights[axis] + _EPS
        lo = np.maximum(lo, seed[axis] - radius)
        hi = np.minimum(hi, seed[axis] + radius)
        keep = lo <= hi
        lo, hi, signs = lo[keep], hi[keep], signs[keep]
    frozen = np.inf
    cells = 0
    bound = floor
    while True:
        if cells + len(lo) > max_cells:
            return NearestIK(best, cost, bound, cells, "budget")
        cells += len(lo)
        possible, lb, trial = _classify(
            s, flange, signs.T, lo, hi, seed=seed, axis=axis, fixed=fixed
        )
        keep = possible & (lb < cost)
        lo, hi, signs, lb = lo[keep], hi[keep], signs[keep], lb[keep]
        mid = (lo + hi) / 2
        if len(mid):
            if fixed:
                rows = fixed.candidates(s, flange, seed, trial[keep])
                valid, row = s._select(rows, target, seed)
            else:
                mask, rows = s._solve_config_batch(
                    target, flange, seed, trial[keep], signs
                )
                valid, row = s._nearest(rows[mask], seed)
            if valid:
                value = float(np.linalg.norm((row - seed) * weights))
                if value < cost:
                    best, cost = row, value
        # Never drop a lower bound when a cell is frozen or the budget ends.
        bound = min(cost, frozen, float(lb.min(initial=np.inf)))
        if best is not None and cost - bound <= cost_tolerance:
            return NearestIK(best, cost, bound, cells, "tolerance")
        stop = (hi - lo <= angle_tolerance) | (mid <= lo) | (mid >= hi)
        # A later incumbent can only improve. A cell within tolerance
        # now will never need another subdivision.
        stop |= lb >= cost - cost_tolerance
        frozen = min(frozen, float(lb[stop].min(initial=np.inf)))
        split = (~stop) & (lb < cost)
        if not split.any():
            reason = "resolution" if np.isfinite(frozen) else "empty"
            return NearestIK(best, cost, bound, cells, reason)
        left, right = lo[split], hi[split]
        knots = left[:, None] + (right - left)[:, None] * np.arange(5) / 4
        knots[:, -1] = right
        lo, hi = knots[:, :-1].ravel(), knots[:, 1:].ravel()
        signs = np.repeat(signs[split], 4, axis=0)
