"""Adaptive bounds on the J4 parameter of one Diana 7 configuration."""

from dataclasses import dataclass

import numpy as np

# Allow for roundoff in the double-precision trigonometric expressions.
_EPS = 5e-14


@dataclass(frozen=True)
class Q4Intervals:
    """Closed intervals in radians. Unresolved cells may contain feasible points."""

    feasible: tuple[tuple[float, float], ...]
    uncertain: tuple[tuple[float, float], ...]


def _merge(cells):
    merged = []
    for left, right in sorted(cells):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((float(left), float(right)))
    return tuple(merged)


def _angle_radius(norm, error):
    """Largest direction change of a vector in a disk around its nominal value."""
    ratio = error / np.maximum(norm, _EPS)
    return np.where(norm <= error, np.pi, np.arcsin(np.minimum(ratio, 1.0)))


def _classify(s, flange, branch, lo, hi):
    """Bound every joint over a batch of J4 cells, using midpoint and radius."""
    q = (lo + hi) / 2
    h = (hi - lo) / 2
    x, y, A, B, C, k = s._wrist_circle(flange, q)
    rho2 = x * x + y * y
    p = s._origins[:, :3, 3]
    # A, B and C each consist of a constant and a first harmonic.
    # Taylor's remainder is bounded by amplitude * h² / 2.
    _, fc, fs = s._factors
    e = p[6, 0]
    amp = np.hypot(p[3, 0], p[2, 1])
    da = abs(B - p[4, 1]) * h + amp * h * h / 2 + _EPS
    db = abs(A - p[4, 0]) * h + amp * h * h / 2 + _EPS
    dc = (
        abs(-fc * np.sin(q) + fs / 2 * np.cos(q)) * h + np.hypot(fc, fs / 2) * h * h / 2
    ) / (2 * e) + _EPS

    a = 1 - k * k
    D = C * C + a * (A * A - rho2)
    dd = (2 * abs(C) + dc) * dc + a * (2 * abs(A) + da) * da + _EPS
    possible = D + dd >= 0
    inside = D - dd > 0
    root = np.sqrt(np.maximum(D, 0))
    dr = np.maximum(
        np.sqrt(np.maximum(D + dd, 0)) - root, root - np.sqrt(np.maximum(D - dd, 0))
    )
    X = (-k * C + branch.root * root) / a
    dx = (abs(k) * dc + dr) / a + _EPS
    # An interval touching A=0 needs subdivision before division.
    regular = abs(A) > da
    possible &= abs(X) - dx <= abs(A) + da
    inside &= regular & (abs(X) + dx < abs(A) - da)
    cosine = X / np.where(regular, A, 1.0)
    delta = (dx + abs(cosine) * da) / np.where(regular, abs(A) - da, 1.0)
    cosine = np.clip(cosine, -1, 1)
    angle = np.arccos(cosine)
    d5 = np.maximum(
        angle - np.arccos(np.minimum(1, cosine + delta)),
        np.arccos(np.maximum(-1, cosine - delta)) - angle,
    )
    q5 = branch.wrist * angle
    # Reconstruct a reference rotation even if the midpoint lies just
    # outside the real domain. Bound distance from that reference as well.
    xc = A * cosine
    dx += abs(X - xc)
    U = C - k * xc
    du = dc + abs(k) * dx
    V = A * np.sin(q5)
    dv = da + abs(A) * d5
    d7 = _angle_radius(np.hypot(U, V), np.hypot(du, dv) + _EPS)
    # q6 is the difference of the bearings of (-X-c,B) and (U-e,z-p7y).
    z = flange[:3, 2] @ (flange[:3, 3] - p[0])
    d6 = _angle_radius(np.hypot(xc + p[5, 0], B), np.hypot(dx, db) + _EPS)
    d6 += _angle_radius(np.hypot(U - e, z - p[6, 1]), du + _EPS)
    # Reference angles for J6 must use the same U as the bearing bound.
    q6 = np.arctan2(B, -xc - p[5, 0]) - np.arctan2(z - p[6, 1], U - e)
    q7 = np.arctan2(V, U) - np.arctan2(y, x)
    # A shoulder rotation can move by at most the sum of the four
    # downstream angular deviations. Bound its two projected azimuths.
    from diana_7_solver import _rotation

    r = s._origins[:, :3, :3]
    m = r[0].T @ flange[:3, :3]
    for j, theta in ((6, q7), (5, q6), (4, q5), (3, q)):
        m = m @ _rotation(2, -theta) @ r[j].T
    sin2 = np.hypot(m[:, 0, 2], m[:, 1, 2])
    q2 = branch.shoulder * np.arctan2(sin2, m[:, 2, 2])
    q1 = np.arctan2(-branch.shoulder * m[:, 1, 2], -branch.shoulder * m[:, 0, 2])
    q3 = np.arctan2(-branch.shoulder * m[:, 2, 1], branch.shoulder * m[:, 2, 0])
    d2 = np.minimum(np.pi, h + d5 + d6 + d7 + _EPS)
    outer = _angle_radius(sin2, d2)
    # Near a free coordinate retain candidates until subdivision resolves it.
    ambiguous = ~regular | (rho2 < 1e-24) | (d6 >= np.pi) | (d7 >= np.pi)
    inside &= ~ambiguous & (outer < np.pi)
    for j, theta, error in (
        (0, q1, outer),
        (1, q2, d2),
        (2, q3, outer),
        (4, q5, d5),
        (5, q6, d6),
        (6, q7, d7),
    ):
        lower, upper = s.lower_position_limits[j], s.upper_position_limits[j]
        width = (upper - lower) / 2
        if width >= np.pi:
            continue
        distance = abs((theta - (upper + lower) / 2 + np.pi) % (2 * np.pi) - np.pi)
        possible &= ambiguous | (distance - error <= width + _EPS)
        inside &= distance + error <= width - _EPS
    return possible, inside


def feasible_intervals(s, target, branch, tolerance, max_cells):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if not isinstance(max_cells, (int, np.integer)) or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")
    flange = s._flange(target)
    intervals = s.get_q4_intervals(target)
    good, pending = [], []
    if intervals:
        lo, hi = np.asarray(intervals).T
        while len(lo):
            if len(lo) > max_cells:
                pending.extend(zip(lo, hi, strict=True))
                break
            max_cells -= len(lo)
            possible, inside = _classify(s, flange, branch, lo, hi)
            good.extend(zip(lo[inside], hi[inside], strict=True))
            mid = (lo + hi) / 2
            stop = (hi - lo <= tolerance) | (mid <= lo) | (mid >= hi)
            unresolved = possible & ~inside
            keep = unresolved & stop
            pending.extend(zip(lo[keep], hi[keep], strict=True))
            split = unresolved & ~stop
            lo, hi = np.r_[lo[split], mid[split]], np.r_[mid[split], hi[split]]
    return Q4Intervals(_merge(good), _merge(pending))
