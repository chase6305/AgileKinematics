"""Check the exact Diana 7 shoulder closure at prescribed J1 and J7.

Research diagnostic, not a replacement for solve_q7. All transforms are local
to the bundled robot. No iterative IK or search is used by the reduction.
"""

import numpy as np

from diana_7_solver import Diana7Solver, _quartic_real, _rotation


def shoulder_offset(solver):
    """Signed separation of the two consecutive shoulder intersections."""
    r3 = solver._origins[2, :3, :3]
    return -solver._origins[2, 1, 3] * r3[2, 2] / r3[1, 2]


def reduce_pose(solver, target, q1, q7, *, refactor=False):
    """Return candidate rows and signed scalar closure errors at (q1,q7).

    For each real elbow root, displacement and orientation up to Link3
    are known. The shoulder can realize that Link3 orientation iff the
    remaining scalar residual vanishes (away from degenerate cases).
    """
    flange = solver._flange(target)
    r = solver._origins[:, :3, :3]
    p = solver._origins[:, :3, 3]
    pre2 = r[0] @ _rotation(2, q1) @ r[1]
    center = p[0] + shoulder_offset(solver) * pre2[:, 2]
    r6 = flange[:3, :3] @ _rotation(2, -q7) @ r[6].T
    d = r6.T @ (flange[:3, 3] - center) - p[6]
    # Vector from the shifted center to Joint4, before rotating J4.
    arm = p[3].copy()
    arm[2] += p[2, 1] / r[2, 1, 2]
    u = r[3].T @ arm
    # V=R45.T @ (Rz(-q4) @ u + p5). Store the coefficients of
    # 1, cos(q4), sin(q4) in each column, then substitute t=tan(q4/2).
    basis = np.array([[0.0, u[0], u[1]], [0.0, u[1], -u[0]], [u[2], 0.0, 0.0]])
    half = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [0.0, 2.0, 0.0]])
    den = half[0]
    v = r[4].T @ (basis @ half + np.outer(p[4], den))
    c = p[5, 0]
    k = r[5, :, 2]
    # X,Y are the transverse components of Rz(-q5) @ V.
    norm2 = (u @ u + p[4] @ p[4]) * den + 2 * p[4] @ basis @ half
    x = ((d @ d - c * c) * den - norm2) / (2 * c)
    y = ((d[2] - k[0] * c) * den - k[0] * x - k[2] * v[2]) / k[1]

    def square(w):
        return np.convolve(w, w)

    poly = square(x) + square(y) - square(v[0]) - square(v[1])
    _, q4 = _quartic_real(poly[None, :])
    coeff = np.stack((np.ones_like(q4), np.cos(q4), np.sin(q4)))
    vec = r[4].T @ (basis @ coeff + p[4, :, None])
    xx = (d @ d - c * c - np.sum(vec * vec, axis=0)) / (2 * c)
    yy = (d[2] - k[0] * (xx + c) - k[2] * vec[2]) / k[1]
    q5 = np.arctan2(vec[1], vec[0]) - np.arctan2(yy, xx)
    before6 = r[5].T @ np.stack((xx + c, yy, vec[2]))
    q6 = np.arctan2(before6[1], before6[0]) - np.arctan2(d[1], d[0])
    r3 = (
        r6
        @ _rotation(2, -q6)
        @ r[5].T
        @ _rotation(2, -q5)
        @ r[4].T
        @ _rotation(2, -q4)
        @ r[3].T
    )
    rel = pre2.T @ r3
    residual = rel[:, 2, 2] - r[2, 2, 2]
    if refactor:
        # Resolve the exact shoulder rotation without constraining J1.
        # This removes the orientation residual, but changes the center.
        m = r[0].T @ r3
        sine, cosine = r[2, 1, 2], r[2, 2, 2]
        beta = np.arctan2(np.hypot(m[:, 0, 2], m[:, 1, 2]), m[:, 2, 2])
        half_angle = np.sin(beta / 2) / sine
        valid = half_angle <= 1 + 1e-14
        q2 = 2 * np.arcsin(np.minimum(half_angle[valid], 1))
        q2 = np.r_[q2, -q2]
        idx = np.tile(np.flatnonzero(valid), 2)
        m = m[idx]
        q1_new = np.arctan2(m[:, 1, 2], m[:, 0, 2]) - np.arctan2(
            cosine * (np.cos(q2) - 1), -np.sin(q2)
        )
        z3 = r[2].T @ _rotation(2, -q2) @ r[1].T @ _rotation(2, -q1_new) @ m
        q3 = np.arctan2(z3[:, 1, 0], z3[:, 0, 0])
        rows = np.column_stack(
            (q1_new, q2, q3, q4[idx], q5[idx], q6[idx], np.full_like(q2, q7))
        )
        return rows, residual[idx]
    q2 = np.arctan2(-rel[:, 0, 2], rel[:, 1, 2])
    z3 = r[2].T @ _rotation(2, -q2) @ rel
    q3 = np.arctan2(z3[:, 1, 0], z3[:, 0, 0])
    rows = np.column_stack(
        (np.full_like(q4, q1), q2, q3, q4, q5, q6, np.full_like(q4, q7))
    )
    return rows, residual


def refactored_candidate(solver, target, q7, seed):
    """Approximate two-stage solve. No ground-truth J1 or iterative refinement."""
    ok, estimate = solver.solve_q7(target, q7, seed, analytical=True)
    if not ok:
        return None
    rows, _ = reduce_pose(solver, target, estimate[0], q7, refactor=True)
    rows = solver._map_limits(rows, estimate)
    if not len(rows):
        return None
    return solver._nearest(rows, estimate)[1]


def experiment(count=300):
    s = Diana7Solver()
    print("Current URDF signed offset (m)", shoulder_offset(s))
    # Reproduce the historical experiment without changing the bundled files.
    half, pi = 1.570796327, 3.14159
    s._origins[:, :3, :3] = _rotation(
        0, np.array([pi, half, -half, half, -half, -half, -half])
    )
    s._origins[5, :3, :3] = _rotation(1, pi) @ _rotation(0, -half)
    print("Previous URDF signed offset (m)", shoulder_offset(s))
    qs = np.random.default_rng(13).uniform(
        s.lower_position_limits, s.upper_position_limits, (count, 7)
    )
    for label in ("reference J1", "estimated J1"):
        data = []
        for q, target in zip(qs, s.get_fk(qs), strict=True):
            j1 = q[0]
            if label == "estimated J1":
                ok, estimate = s.solve_q7(target, q[6], np.zeros(7), analytical=True)
                if not ok:
                    continue
                j1 = estimate[0]
            rows, err = reduce_pose(s, target, j1, q[6])
            if not len(rows):
                continue
            i = np.argmin(abs(err))
            actual = s.get_fk(rows[i])
            data.append(
                [
                    abs(err[i]),
                    np.linalg.norm(actual[:3, 3] - target[:3, 3]),
                    np.linalg.norm(actual[:3, :3] - target[:3, :3]) / np.sqrt(2),
                ]
            )
        print(label, len(data), "/", count, "|closure|, position (m), rotation chord")
        print("median, max", np.percentile(data, [50, 100], axis=0))

    compare(s, qs)
    singular = qs[:100].copy()
    singular[:, 1] = 0
    print("Shoulder singularity (J2=0)")
    compare(s, singular)


def compare(s, qs):
    count = len(qs)
    for label in ("baseline", "refactored"):
        errors = []
        for q, target in zip(qs, s.get_fk(qs), strict=True):
            seed = np.zeros(7)
            if label == "baseline":
                _, candidate = s.solve_q7(target, q[6], seed, analytical=True)
            else:
                candidate = refactored_candidate(s, target, q[6], seed)
            if candidate is None:
                continue
            actual = s.get_fk(candidate)
            errors.append(
                [
                    np.linalg.norm(actual[:3, 3] - target[:3, 3]),
                    np.linalg.norm(actual[:3, :3] - target[:3, :3]) / np.sqrt(2),
                ]
            )
        print(label, len(errors), "/", count, "position (m), rotation chord")
        if errors:
            print("median, max", np.percentile(errors, [50, 100], axis=0))
            print(
                "within 1e-12 in both metrics", np.sum(np.max(errors, axis=1) <= 1e-12)
            )


if __name__ == "__main__":
    experiment()
