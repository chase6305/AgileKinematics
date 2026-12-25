"""Adaptive joint-limit bounds and fixed-TCP paths for Diana 7."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from _diana_geometry import _rotation

# Allow for roundoff in the double-precision trigonometric expressions.
_EPS = 5e-14
BRANCHES = tuple(product((-1, 1), repeat=3))


@dataclass(frozen=True)
class Q4Intervals:
    """Closed intervals in radians. Unresolved cells may contain feasible points."""

    feasible: tuple[tuple[float, float], ...]
    uncertain: tuple[tuple[float, float], ...]


def _merge(cells):
    merged = []
    for left, right in sorted(cells):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(float(right), merged[-1][1]))
        else:
            merged.append((float(left), float(right)))
    return tuple(merged)


def _angle_radius(norm, error):
    """Largest direction change of a vector in a disk around its nominal value."""
    ratio = error / np.maximum(norm, _EPS)
    return np.where(norm <= error, np.pi, np.arcsin(np.minimum(ratio, 1.0)))


def _direction_change(x, y, sx, sy, rx, ry, distance):
    """First-order angular change and a bound for its remainder.

    Expand arg(z+dz)-arg(z) as Im(log(1+dz/z)). Terms after the first
    have total magnitude <= r²/(2(1-r)) for r=|dz|/|z| < 1.
    """
    norm = np.maximum(np.hypot(x, y), _EPS)
    slope = (x * sy - y * sx) / norm**2
    ratio = distance / norm
    remainder = np.hypot(rx, ry) / norm + 0.5 * ratio**2 / np.maximum(1 - ratio, _EPS)
    return slope, remainder


def _wrist_bounds(s, flange, q, h, root_sign, wrist):
    """Bound the wrist angles and their linearization errors on J4 cells."""
    x, y, A, B, C, k = s._wrist_circle(flange, q)
    rho2 = x * x + y * y
    p = s._origins[:, :3, 3]
    # A, B and C each consist of a constant and a first harmonic.
    # Taylor's remainder is bounded by amplitude * h² / 2.
    _, fc, fs = s._factors
    e = p[6, 0]
    amp = np.hypot(p[3, 0], p[2, 1])
    # sX is the signed first-order change over half a cell, rX bounds
    # the Taylor remainder, dX bounds the total absolute change.
    sa = (B - p[4, 1]) * h
    sb = -(A - p[4, 0]) * h
    sc = (-fc * np.sin(q) + fs / 2 * np.cos(q)) * h / (2 * e)
    ra = rb = amp * h * h / 2 + _EPS
    rc = np.hypot(fc, fs / 2) * h * h / (4 * e) + _EPS
    da, db, dc = abs(sa) + ra, abs(sb) + rb, abs(sc) + rc
    a = 1 - k * k
    D = C * C + a * (A * A - rho2)
    sd = 2 * (C * sc + a * A * sa)
    rd = 2 * (abs(C) * rc + a * abs(A) * ra) + dc**2 + a * da**2 + _EPS
    dd = abs(sd) + rd
    possible = D + dd >= 0
    inside = D - dd > 0
    root = np.sqrt(np.maximum(D, 0))
    dr = np.maximum(
        np.sqrt(np.maximum(D + dd, 0)) - root, root - np.sqrt(np.maximum(D - dd, 0))
    )
    X = (-k * C + root_sign * root) / a
    # 2 sqrt(D) d(sqrt(D)) = dD - d(sqrt(D))² (finite differences).
    den = 2 * np.where(D > 0, root, 1.0)
    sx = (-k * sc + root_sign * sd / den) / a
    rx = (abs(k) * rc + (rd + dr**2) / den) / a + _EPS
    dx = (abs(k) * dc + dr) / a + _EPS
    # Taylor expansions are unavailable outside the real domain. There
    # the interval of square roots still gives a valid absolute bound.
    dx = np.where(D > 0, np.minimum(dx, abs(sx) + rx), dx)
    # An interval touching A=0 needs subdivision before division.
    regular = abs(A) > da
    possible &= abs(X) - dx <= abs(A) + da
    inside &= regular & (abs(X) + dx < abs(A) - da)
    cosine = X / np.where(regular, A, 1.0)
    delta = (dx + abs(cosine) * da) / np.where(regular, abs(A) - da, 1.0)
    ss = (sx - sa * cosine) / np.where(regular, A, 1.0)
    rs = (rx + ra * abs(cosine) + da * delta) / np.where(regular, abs(A), 1.0) + _EPS
    delta = np.where(D > 0, np.minimum(delta, abs(ss) + rs), delta)
    valid_center = (abs(cosine) < 1) & (D > 0) & regular
    cosine = np.clip(cosine, -1, 1)
    angle = np.arccos(cosine)
    d5 = np.maximum(
        angle - np.arccos(np.minimum(1, cosine + delta)),
        np.arccos(np.maximum(-1, cosine - delta)) - angle,
    )
    q5 = wrist * angle
    sin5 = np.sin(q5)
    safe = np.where(valid_center, sin5, 1.0)
    s5 = -ss / safe
    r5 = (rs + 0.5 * d5 * d5) / abs(safe) + _EPS
    # Reconstruct a reference rotation even if the midpoint lies just
    # outside the real domain. Bound distance from that reference as well.
    xc = A * cosine
    dx += abs(X - xc)
    U = C - k * xc
    du = dc + abs(k) * dx
    V = A * sin5
    su = sc - k * sx
    ru = rc + abs(k) * rx
    sv = sa * sin5 + A * cosine * s5
    rv = ra + abs(A) * (r5 + 0.5 * d5 * d5) + da * d5
    dv = da + abs(A) * d5
    dv = np.where(valid_center, np.minimum(dv, abs(sv) + rv), dv)
    dist7 = np.hypot(du, dv) + _EPS
    d7 = _angle_radius(np.hypot(U, V), dist7)
    s7, r7 = _direction_change(U, V, su, sv, ru, rv, dist7)
    d7 = np.where(valid_center, np.minimum(d7, abs(s7) + r7 + _EPS), d7)
    # q6 is the difference of the bearings of (-X-c,B) and (U-e,z-p7y).
    z = flange[:3, 2] @ (flange[:3, 3] - p[0])
    dist6 = np.hypot(dx, db) + _EPS
    d6 = _angle_radius(np.hypot(xc + p[5, 0], B), dist6)
    d6 += _angle_radius(np.hypot(U - e, z - p[6, 1]), du + _EPS)
    s6a, r6a = _direction_change(-xc - p[5, 0], B, -sx, sb, rx, rb, dist6)
    s6b, r6b = _direction_change(U - e, z - p[6, 1], su, 0.0, ru, 0.0, du + _EPS)
    s6 = s6a - s6b
    r6 = r6a + r6b
    # The two bearings can move together. Bound their difference directly.
    d6 = np.where(valid_center, np.minimum(d6, abs(s6) + r6 + _EPS), d6)
    # Reference angles for J6 must use the same U as the bearing bound.
    q6 = np.arctan2(B, -xc - p[5, 0]) - np.arctan2(z - p[6, 1], U - e)
    q7 = np.arctan2(V, U) - np.arctan2(y, x)
    # Near a free coordinate retain candidates until subdivision resolves it.
    ambiguous = ~regular | (rho2 < 1e-24) | (d6 >= np.pi) | (d7 >= np.pi)
    angles = (q5, q6, q7)
    radii = (d5, d6, d7)
    # The rotation error uses only the sum of the remainders.
    remainder = np.where(valid_center, r7 + r6 + r5, np.inf)
    return (
        possible,
        inside,
        ambiguous,
        angles,
        radii,
        (s5, s6, s7),
        remainder,
        (r5, r6, r7),
    )


def _shoulder_bounds(
    s, flange, q, h, shoulder, angles, radii, slopes, remainder, *, optimize, free
):
    q5, q6, q7 = angles
    d5, d6, d7 = radii
    s5, s6, s7 = slopes
    # A shoulder rotation can move by at most the sum of the four
    # downstream angular deviations. Bound its two projected azimuths.

    r = s._origins[:, :3, :3]
    m = r[0].T @ flange[:3, :3]
    omega = 0.0
    for j, theta, slope in (
        (6, q7, s7),
        (5, q6, s6),
        (4, q5, s5),
        (3, q, 0 * h if free else h),
    ):
        omega = omega - m[..., :, 2] * slope[:, None]
        m = m @ _rotation(2, -theta) @ r[j].T
    sin2 = np.hypot(m[:, 0, 2], m[:, 1, 2])
    q2 = shoulder * np.arctan2(sin2, m[:, 2, 2])
    q1 = np.arctan2(-shoulder * m[:, 1, 2], -shoulder * m[:, 0, 2])
    q3 = np.arctan2(-shoulder * m[:, 2, 1], shoulder * m[:, 2, 0])
    d2 = np.minimum(np.pi, h + d5 + d6 + d7 + _EPS)
    outer = _angle_radius(sin2, d2)
    # Bound the residual of the first-order rotation product. The second
    # derivative norm along the joint increment is <= sum(|dq_i|)².
    rot_error = remainder + 0.5 * d2 * d2 + _EPS
    vx, vy, vz = m[:, :, 2].T
    wx, wy, wz = omega.T
    rate1 = np.hypot(wy * vz - wz * vy, wz * vx - wx * vz)
    rate3 = np.hypot(wx, wy)
    d1 = _angle_radius(sin2, np.minimum(d2, rate1 + rot_error))
    d3 = _angle_radius(sin2, np.minimum(d2, rate3 + rot_error))
    d2 = np.minimum(
        d2,
        np.minimum(rate3 + rot_error, np.hypot(rate1, wx * vy - wy * vx) + rot_error)
        * np.pi
        / 2,
    )
    linear = None
    if optimize:
        # First-order entries of delta M = [omega]x M, in the coordinates
        # used by the two azimuths and the shoulder inclination.
        xdot, ydot = wy * vz - wz * vy, wz * vx - wx * vz
        adot = wx * m[:, 1, 0] - wy * m[:, 0, 0]
        bdot = wx * m[:, 1, 1] - wy * m[:, 0, 1]
        den = np.maximum(sin2, _EPS)
        s1 = (vx * ydot - vy * xdot) / den**2
        s2 = -shoulder * (wx * vy - wy * vx) / den
        s3 = (m[:, 2, 1] * adot - m[:, 2, 0] * bdot) / den**2
        # The projected-vector perturbation is bounded by the rotation
        # increment. Bound the tail of log(1+z) for both azimuths.
        ratio = (h + d5 + d6 + d7 + _EPS) / den
        azimuth = rot_error / den + 0.5 * ratio**2 / np.maximum(1 - ratio, _EPS)
        inclination = (rot_error + 0.5 * d2 * d2) / den
        linear = (s1, s2, s3), (azimuth, inclination, azimuth), m
    return (q1, q2, q3), (d1, d2, d3), outer < np.pi, linear


def _enclose(s, flange, shoulder, q, h, wrist, *, optimize=False, free=False):
    """Combine downstream bounds with the shoulder rotation and all limits."""
    possible, inside, ambiguous, wrist_q, wrist_d, slopes, remainder, wrist_errors = (
        wrist
    )
    shoulder_q, shoulder_d, regular, linear = _shoulder_bounds(
        s,
        flange,
        q,
        h,
        shoulder,
        wrist_q,
        wrist_d,
        slopes,
        remainder,
        optimize=optimize,
        free=free,
    )
    angles = (*shoulder_q, q, *wrist_q)
    radii = (*shoulder_d, h, *wrist_d)
    inside &= ~ambiguous & regular
    for j, (theta, error) in enumerate(zip(angles, radii, strict=True)):
        if j == 3:
            continue  # Geometric cells already respect the physical J4 limits.
        lower, upper = s.lower_position_limits[j], s.upper_position_limits[j]
        width = (upper - lower) / 2
        if width >= np.pi:
            continue
        distance = abs((theta - (upper + lower) / 2 + np.pi) % (2 * np.pi) - np.pi)
        possible &= ambiguous | (distance - error <= width + _EPS)
        inside &= distance + error <= width - _EPS
    if not optimize:
        return possible, inside, angles, radii
    shoulder_slopes, shoulder_errors, matrix = linear
    zero = np.zeros_like(h)
    tangent = np.column_stack((*shoulder_slopes, zero if free else h, *slopes))
    errors = np.column_stack((*shoulder_errors, h if free else zero, *wrist_errors))
    errors[ambiguous | ~np.isfinite(remainder)] = np.inf
    errors[~regular, :3] = np.inf
    bounds = np.column_stack(radii)
    bounds[ambiguous] = np.pi
    bounds[~regular, 0] = bounds[~regular, 2] = np.pi
    delta = h + sum(wrist_d) + _EPS
    pole = (abs(matrix[:, 2, 2]) > 1 - 1e-8) & ~ambiguous & (delta < 1.0)
    return (
        possible,
        np.column_stack(angles),
        bounds,
        tangent,
        errors,
        pole,
        matrix,
        delta,
    )


def _classify(s, flange, branch, lo, hi, *, step=None):
    """Bound every joint over a batch of J4 cells, using midpoint and radius."""
    shoulder, root_sign, wrist = branch
    q = (lo + hi) / 2
    h = (hi - lo) / 2
    wrist = _wrist_bounds(s, flange, q, h, root_sign, wrist)
    possible, inside, angles, radii = _enclose(s, flange, shoulder, q, h, wrist)
    if step is not None:
        radii = np.column_stack(radii)
        centers = np.column_stack(angles)
        small = inside & (np.max(radii, axis=1) <= step / 2)
        return small, centers, radii
    return possible, inside


def feasible_intervals(s, target, branches, tolerance, max_cells):
    """Subdivide all requested branches together, retaining per-branch budgets."""
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if (
        isinstance(max_cells, bool)
        or not isinstance(max_cells, (int, np.integer))
        or max_cells < 1
    ):
        raise ValueError("max_cells must be a positive integer")
    flange = s._flange(target)
    intervals = s._geometric_intervals(flange)
    if not intervals:
        return {key: Q4Intervals((), ()) for key in branches}

    # Each row is one interval. owner maps it back to a branch throughout
    # subdivision. Running out of work on one branch cannot starve another.
    signs = np.asarray(branches, dtype=float)
    count = len(branches)
    remaining = np.full(count, max_cells, dtype=np.int64)
    owner = np.repeat(np.arange(count), len(intervals))
    lo, hi = np.tile(intervals, (count, 1)).T
    good, pending = [], []
    while len(lo):
        needed = np.bincount(owner, minlength=count)
        exhausted = needed > remaining
        if exhausted.any():
            stop = exhausted[owner]
            pending.extend(zip(owner[stop], lo[stop], hi[stop], strict=True))
            lo, hi, owner = lo[~stop], hi[~stop], owner[~stop]
            if not len(lo):
                break
        remaining -= np.where(exhausted, 0, needed)
        possible, inside = _classify(s, flange, signs[owner].T, lo, hi)
        good.extend(zip(owner[inside], lo[inside], hi[inside], strict=True))
        mid = (lo + hi) / 2
        stop = (hi - lo <= tolerance) | (mid <= lo) | (mid >= hi)
        unresolved = possible & ~inside
        keep = unresolved & stop
        pending.extend(zip(owner[keep], lo[keep], hi[keep], strict=True))
        split = unresolved & ~stop
        if not split.any():
            break
        left = lo[split]
        right = hi[split]
        # Quarters halve the number of vectorized rounds vs bisection,
        # without an eightfold fan-out near singularities.
        knots = left[:, None] + (right - left)[:, None] * np.arange(5) / 4
        knots[:, -1] = right
        lo = knots[:, :-1].ravel()
        hi = knots[:, 1:].ravel()
        owner = np.repeat(owner[split], 4)

    def grouped(cells):
        groups = [[] for _ in branches]
        for index, left, right in cells:
            groups[index].append((left, right))
        return [_merge(group) for group in groups]

    return {
        key: Q4Intervals(inner, uncertain)
        for key, inner, uncertain in zip(
            branches, grouped(good), grouped(pending), strict=True
        )
    }


@dataclass(frozen=True)
class JointPath:
    """Verified samples including the starting pose, without timing or collision checks."""

    joints: np.ndarray
    reason: str

    @property
    def reached(self):
        return self.reason == "reached"


@dataclass(frozen=True)
class Q4Path(JointPath):
    """Fixed TCP. Stops at a boundary, uncertainty, budget, winding or verification failure."""


@dataclass(frozen=True)
class Q4Sweep:
    """Both directions of the current winding, ordered by increasing J4.

    joints[index] is the supplied pose. The interval map covers all eight
    branches and may contain feasible components outside this path.
    """

    joints: np.ndarray
    index: int
    signs: tuple[int, int, int]
    intervals: dict[tuple[int, int, int], Q4Intervals]
    lower_reason: str
    upper_reason: str


def _validate_start(s, start, max_joint_step):
    if (
        not np.isscalar(max_joint_step)
        or not np.isfinite(max_joint_step)
        or not 0 < max_joint_step < np.pi
    ):
        raise ValueError("max_joint_step must be between zero and pi")
    if np.any((start < s.lower_position_limits) | (start > s.upper_position_limits)):
        raise ValueError("Initial joints must be within limits")


def _validate_trace(s, start, max_joint_step, max_points, tolerance):
    _validate_start(s, start, max_joint_step)
    if not isinstance(max_points, (int, np.integer)) or max_points < 2:
        raise ValueError("max_points must be an integer >= 2")
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")


def _winding_crossing(s, start, wide, centers, radii):
    """First cell whose lifted angular bounds reach outside the physical limits."""
    lifted = np.unwrap(np.vstack((start[wide], centers[:, wide])), axis=0)[1:]
    outside = np.any(
        (lifted - radii[:, wide] < s.lower_position_limits[wide])
        | (lifted + radii[:, wide] > s.upper_position_limits[wide]),
        axis=1,
    )
    return int(np.argmax(outside)) if outside.any() else None


def trace_q4(s, start, goal, max_joint_step, max_points, tolerance):
    """Refine a monotone J4 path while preserving a single branch and winding."""
    if not np.isscalar(goal) or not np.isfinite(goal):
        raise ValueError("q4_goal must be a finite scalar")
    _validate_trace(s, start, max_joint_step, max_points, tolerance)
    if start[3] == goal:
        return Q4Path(start[None].copy(), "reached")
    config = s.get_configuration(start)
    target = s.get_fk(start)
    lower, upper = s.lower_position_limits, s.upper_position_limits
    # For a small command, try to prove the entire requested cell directly.
    # Both the whole-cell test and the endpoint verification remain mandatory.
    if lower[3] <= goal <= upper[3] and abs(goal - start[3]) <= max_joint_step:
        bounds = np.sort([start[3], goal])
        small, centers, radii = _classify(
            s,
            s._flange(target),
            config.signs,
            bounds[:1],
            bounds[1:],
            step=max_joint_step,
        )
        wide = (upper - lower) >= 2 * np.pi
        if small[0] and (
            not wide.any() or _winding_crossing(s, start, wide, centers, radii) is None
        ):
            path = _sample_path(
                s,
                target,
                start,
                config.signs,
                np.array([start[3], goal]),
                "reached",
                max_joint_step,
            )
            if path.reached:
                return path
    zones = s.get_feasible_q4_intervals(target, config, tolerance=tolerance)
    return _paths(
        s,
        target,
        start,
        config.signs,
        zones,
        (goal,),
        max_joint_step,
        max_points,
        tolerance,
    )[0]


def sweep_q4(s, start, max_joint_step, max_points, tolerance):
    _validate_trace(s, start, max_joint_step, max_points, tolerance)
    signs = s.get_configuration(start).signs
    target = s.get_fk(start)
    zones = s.get_all_feasible_q4_intervals(target, tolerance=tolerance)
    goals = (s.lower_position_limits[3], s.upper_position_limits[3])
    left, right = _paths(
        s,
        target,
        start,
        signs,
        zones[signs],
        goals,
        max_joint_step,
        max_points,
        tolerance,
    )
    return Q4Sweep(
        np.vstack((left.joints[::-1], right.joints[1:])),
        len(left.joints) - 1,
        signs,
        zones,
        left.reason,
        right.reason,
    )


def _paths(
    s, target, start, signs, zones, goals, max_joint_step, max_points, tolerance
):
    """Refine the two sides in one batch, with independent winding and point caps."""
    q4 = start[3]
    component = next(((l, r) for l, r in zones.feasible if l <= q4 <= r), None)
    if component is None:
        return [
            Q4Path(start[None].copy(), "reached" if goal == q4 else "uncertain")
            for goal in goals
        ]
    flange = s._flange(target)
    wide = (s.upper_position_limits - s.lower_position_limits) >= 2 * np.pi
    paths = []
    reasons = []
    for goal in goals:
        end = float(np.clip(goal, *component))
        paths.append(np.array([q4, end]) if end != q4 else np.array([q4]))
        reasons.append("reached" if end == goal else "boundary")
    active = [i for i, knots in enumerate(paths) if len(knots) > 1]
    while active:
        a = np.concatenate([paths[i][:-1] for i in active])
        b = np.concatenate([paths[i][1:] for i in active])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        small, centers, radii = _classify(s, flange, signs, lo, hi, step=max_joint_step)
        cursor = 0
        next_active = []
        for i in active:
            knots = paths[i]
            cell = slice(cursor, cursor + len(knots) - 1)
            cursor = cell.stop
            split = ~small[cell]
            if not split.any():
                if not wide.any():
                    continue
                first = _winding_crossing(s, start, wide, centers[cell], radii[cell])
                if first is None:
                    continue
                if abs(knots[first + 1] - knots[first]) <= tolerance:
                    paths[i] = knots[: first + 1]
                    reasons[i] = "winding"
                    continue
                split[first] = True
            if len(knots) + np.count_nonzero(split) > max_points:
                paths[i] = knots[:1]
                reasons[i] = "budget"
                continue
            left, right = lo[cell][split], hi[cell][split]
            mid = (left + right) / 2
            if np.any((mid <= left) | (mid >= right)):
                paths[i] = knots[:1]
                reasons[i] = "uncertain"
                continue
            paths[i] = np.insert(knots, 1 + np.flatnonzero(split), mid)
            next_active.append(i)
        active = next_active
    return [
        _sample_path(s, target, start, signs, knots, reason, max_joint_step)
        for knots, reason in zip(paths, reasons, strict=True)
    ]


def _sample_path(s, target, start, signs, knots, reason, max_joint_step):
    initial = start[None].copy()
    if len(knots) == 1:
        return Q4Path(initial, reason)
    lower, upper = s.lower_position_limits, s.upper_position_limits
    flange = s._flange(target)
    mask, rows = s._solve_config_batch(
        target, flange, start, knots[1:], np.broadcast_to(signs, (len(knots) - 1, 3))
    )
    # Never jump across a failed row. Lift periodic representatives relative to
    # the preceding point and stop if that physical turn exceeds its limit.
    n = int(np.argmin(mask)) if not mask.all() else len(mask)
    if n < len(mask):
        reason = "verification"
    path = np.vstack((initial, rows[:n]))
    jumps = np.rint(np.diff(path, axis=0) / (2 * np.pi))
    path[1:] -= 2 * np.pi * np.cumsum(jumps, axis=0)
    outside = np.any((path < lower - 1e-12) | (path > upper + 1e-12), axis=1)
    if outside.any():
        path = path[: np.argmax(outside)]
        reason = "winding"
    path = np.clip(path, lower, upper)
    invalid = (
        np.max(abs(np.diff(path, axis=0)), axis=1) > max_joint_step
    ) | ~s._matches(path[1:], target)
    if invalid.any():
        return Q4Path(path[: 1 + np.argmax(invalid)].copy(), "verification")
    return Q4Path(path, reason)
