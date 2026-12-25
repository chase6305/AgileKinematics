"""Small geometric primitives shared by the Diana solver and interval bounds."""

import numpy as np


def _rotation(axis, angle):
    """Right-handed rotation about coordinate axis 0, 1 or 2."""
    r = np.zeros(np.shape(angle) + (3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r[..., axis, axis] = 1
    r[..., i, i] = r[..., j, j] = np.cos(angle)
    r[..., j, i] = np.sin(angle)
    r[..., i, j] = -r[..., j, i]
    return r


def _shoulder_phase(m):
    """Bearing of J1 + sign*J3, choosing the better conditioned projection."""
    sign = np.where(m[:, 2, 2] >= 0, 1.0, -1.0)
    phase = np.arctan2(sign * m[:, 1, 0] - m[:, 0, 1], sign * m[:, 0, 0] + m[:, 1, 1])
    return phase, sign


def _shoulder_pair(lo, hi, weights, seed, phase, sign, radius, *, turn_tol=0.0):
    """Closest legal J1, J3 for a circular interval of J1 + sign*J3.

    Return the adjacent two winding candidates per row, and a mask for
    nonempty intervals. The minimum cost is convex in the unwrapped sum.
    """
    tau = 2 * np.pi
    low = np.where(sign > 0, lo[2], -hi[2])
    high = np.where(sign > 0, hi[2], -lo[2])
    # A zero-width shoulder lock can differ from the recovered phase by
    # a few ulps. Expand only candidate selection, then project back onto
    # the physical sum interval before the final FK check.
    first = np.ceil((lo[0] + low - phase - radius - turn_tol) / tau)
    last = np.floor((hi[0] + high - phase + radius + turn_tol) / tau)
    clipped = np.clip(seed, lo, hi)
    center = clipped[0] + sign * clipped[2]
    turn = np.floor((center - phase) / tau)
    turns = np.clip(turn[:, None] + [0, 1], first[:, None], last[:, None])
    mid = phase[:, None] + tau * turns
    sums = np.clip(center[:, None], mid - radius[:, None], mid + radius[:, None])
    sums = np.clip(sums, (lo[0] + low)[:, None], (hi[0] + high)[:, None])
    w1, w3 = weights[[0, 2]] ** 2
    share = w3 / (w1 + w3) if w1 + w3 else 0.5
    ideal = seed[0] + share * (sums - seed[0] - sign[:, None] * seed[2])
    q1 = np.clip(
        ideal,
        np.maximum(lo[0], sums - high[:, None]),
        np.minimum(hi[0], sums - low[:, None]),
    )
    return q1, sign[:, None] * (sums - q1), first <= last


def _harmonic_roots(offset, cosine, sine):
    """Solve offset + cosine*cos(x) + sine*sin(x) = 0 modulo one turn."""
    radius = np.hypot(cosine, sine)
    if radius == 0 or abs(offset) > radius + 1e-13:
        return np.empty(0)
    phase = np.arctan2(sine, cosine)
    delta = np.arccos(np.clip(-offset / radius, -1, 1))
    return np.array([phase + delta, phase - delta])


def _shoulder_cuts(left, right, lower, upper):
    """Free angles where L Rz(-angle) R reaches a shoulder limit."""
    # Each entry stores its constant, cosine and sine coefficients.
    offset = np.outer(left[:, 2], right[2])
    cosine = left[:, :2] @ right[:2]
    sine = np.outer(left[:, 0], right[1]) - np.outer(left[:, 1], right[0])
    s = np.stack((offset, cosine, sine), axis=2)
    equations = []
    for q1, q2, q3 in (
        lower[:3],
        upper[:3],
    ):
        # Collinearity covers both opposite atan2 branches.
        equations.extend(
            (
                s[1, 2] * np.cos(q1) - s[0, 2] * np.sin(q1),
                s[2, 2] - [np.cos(q2), 0, 0],
                s[2, 1] * np.cos(q3) + s[2, 0] * np.sin(q3),
            )
        )
    # Include the poles, where the two atan2 arguments vanish together.
    equations.extend((s[0, 2], s[1, 2]))
    a, b, c = np.array(equations).T
    radius = np.hypot(b, c)
    keep = (radius > 0) & (np.abs(a) <= radius + 1e-14)
    phase = np.arctan2(c[keep], b[keep])
    delta = np.arccos(np.clip(-a[keep] / radius[keep], -1, 1))
    return np.r_[phase + delta, phase - delta]


def _quartic_real(poly):
    """Ferrari factorization of rows of quartics in ascending coefficient order.

    Choose t or 1/t to avoid a small leading coefficient. Return the input
    row and angle for each real root, including roots at t=infinity.
    """
    reverse = abs(poly[:, 0]) > abs(poly[:, 4])
    poly[reverse] = poly[reverse, ::-1]
    d, c, b, a = (poly[:, :4] / poly[:, 4, None]).T
    # t = x - a/4, x^4 + p x² + q x + r = 0.
    shift = a / 4
    p = b - 6 * shift**2
    q = c - 2 * shift * (b - 4 * shift**2)
    r = d - shift * (c - shift * (b - 3 * shift**2))
    # (x²+u x+v)(x²-u x+w). The largest real y=u² solves
    # y³+2p y²+(p²-4r)y-q²=0. Use the trigonometric form for three real roots.
    offset = 2 * p / 3
    g = -(p * p / 3 + 4 * r) / 3
    h = (q * q + offset * (p * p / 9 - 4 * r)) / 2
    disc = h * h + g**3
    big = np.cbrt(h + np.copysign(np.sqrt(np.maximum(disc, 0)), h))
    y = big - np.divide(g, big, out=np.zeros_like(g), where=big != 0)
    three = (disc <= 0) & (g < 0)
    radius = np.sqrt(-g[three])
    y[three] = 2 * radius * np.cos(np.arctan2(np.sqrt(-disc[three]), h[three]) / 3)
    y = np.maximum(y - offset, 0)
    u = np.sqrt(y)
    delta = np.divide(q, u, out=np.zeros_like(q), where=u != 0)
    # When u vanishes the quartic is biquadratic.
    delta = np.where(u == 0, np.sqrt(np.maximum(p * p - 4 * r, 0)), delta)
    rad = np.column_stack((-2 * p - y + 2 * delta, -2 * p - y - 2 * delta))
    i, j = np.where(rad >= -1e-12)
    center = (2 * j - 1) * u[i] / 2 - shift[i]
    spread = np.sqrt(np.maximum(0, rad[i, j])) / 2
    t = np.concatenate((center + spread, center - spread))
    i = np.tile(i, 2)
    angle = 2 * np.arctan(t)
    return i, np.where(reverse[i], np.pi - angle, angle)
