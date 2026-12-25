"""Agile Diana 7 kinematics in metres and radians."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TAU = 2 * np.pi


@dataclass(frozen=True)
class Diana7Configuration:
    """J4 in radians and the signs of sin(J2), the quadratic root and sin(J5)."""

    shoulder: int
    root: int
    wrist: int
    redundancy: float

    def __post_init__(self):
        for sign in (self.shoulder, self.root, self.wrist):
            if (
                type(sign) is bool
                or not isinstance(sign, (int, np.integer))
                or sign not in (-1, 1)
            ):
                raise ValueError("Branch signs must be -1 or +1")
        if not isinstance(
            self.redundancy, (int, float, np.integer, np.floating)
        ) or not np.isfinite(self.redundancy):
            raise ValueError("J4 must be a finite angle")


def _rotation(axis, angle):
    """Right-handed rotation about coordinate axis 0, 1 or 2."""
    r = np.zeros(np.shape(angle) + (3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r[..., axis, axis] = 1
    r[..., i, i] = r[..., j, j] = np.cos(angle)
    r[..., j, i] = np.sin(angle)
    r[..., i, j] = -r[..., j, i]
    return r


def _origin(joint):
    origin = joint.find("origin")
    t = np.eye(4)
    t[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
    for axis, angle in enumerate(map(float, origin.get("rpy").split())):
        t[:3, :3] = _rotation(axis, angle) @ t[:3, :3]
    return t


def _joints(q, batch=False):
    q = np.asarray(q, dtype=float)
    if (
        not (q.shape == (7,) or (batch and q.ndim == 2 and q.shape[1] == 7))
        or not np.isfinite(q).all()
    ):
        raise ValueError(
            "Expected finite joint angles of shape (7,) or a supported batch"
        )
    return q


def _pose(t):
    t = np.asarray(t, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-8, rtol=0)
        or np.linalg.det(t[:3, :3]) < 0
    ):
        raise ValueError("Expected a finite rigid transform of shape (4,4)")
    return t.copy()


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


class Diana7Solver:
    dof = 7
    end_link_name = "ee_link"

    def __init__(self, limit_mode="default", *, geometry="urdf"):
        if limit_mode not in ("default", "safe", "soft"):
            raise ValueError("limit_mode must be default, safe or soft")
        folder = Path(__file__).resolve().parents[1] / "Agile/Diana_7"
        if not folder.is_dir():
            import diana7_assets

            folder = Path(diana7_assets.__file__).parent
        suffix = "" if limit_mode == "default" else f"_{limit_mode}_limit"
        self.urdf_path = str(folder / f"Diana_7{suffix}.urdf")
        model = ET.parse(self.urdf_path)
        joints = [model.find(f"joint[@name='Joint{i}']") for i in range(1, 8)]
        self._origins = np.stack([_origin(j) for j in joints])
        if geometry not in ("urdf", "nominal"):
            raise ValueError("geometry must be urdf or nominal")
        self.geometry = geometry
        if geometry == "nominal":
            self._origins[:, :3, :3] = np.rint(self._origins[:, :3, :3])
        self.flange_to_ee = _origin(model.find("joint[@name='jointEE']"))
        self.set_position_limits(
            *[
                [float(j.find("limit").get(k)) for j in joints]
                for k in ("lower", "upper")
            ]
        )
        self.world_to_base = np.eye(4)
        self._tcp = np.eye(4)
        self.ik_nearst_weight = np.ones(7)
        self.set_iteration_params()
        self._reach = np.linalg.norm(self._origins[1:, :3, 3], axis=1).sum()
        self._prepare_quartic()

    def _prepare_quartic(self):
        # After t=tan(q4/2), D=1+t² and A=N/D, write the quartic as
        # F² - 4c²(N² - h² D²). Keep the length terms inside F to avoid cancellation.
        p = self._origins[:, :3, 3]
        a, b, c = p[3, 0], p[4, 0], p[5, 0]
        upper, fore = -p[2, 1], -p[4, 1]
        u = -(a * a + b * b + c * c + upper * upper + fore * fore)
        v, w = -2 * (a * b + upper * fore), 2 * (upper * b - a * fore)
        den = np.array([1.0, 0.0, 1.0])
        numerator = np.array([a + b, -2 * upper, b - a])
        self._factors = (u, v, 2 * w)
        self._arm_poly = numerator
        self._den = den
        self._offset_poly = 4 * c * c * np.convolve(numerator, numerator)
        self._axis_poly = 4 * c * c * np.convolve(den, den)

    def get_dof(self):
        return self.dof

    def get_urdf_path(self):
        return self.urdf_path

    def set_tcp(self, xpos):
        self._tcp = _pose(xpos)

    def get_tcp(self):
        return self._tcp.copy()

    def set_position_limits(self, lower_position_limits, upper_position_limits):
        lower, upper = _joints(lower_position_limits), _joints(upper_position_limits)
        if np.any(lower > upper):
            raise ValueError("Lower limit exceeds upper limit")
        self.lower_position_limits, self.upper_position_limits = (
            lower.copy(),
            upper.copy(),
        )
        return True

    def get_position_limits(self):
        return {
            "lower_position_limits": self.lower_position_limits.tolist(),
            "upper_position_limits": self.upper_position_limits.tolist(),
        }

    def set_ik_nearst_weight(self, ik_weight):
        w = _joints(ik_weight)
        if np.any(w < 0):
            raise ValueError("Weights must be nonnegative")
        self.ik_nearst_weight = w.copy()
        return True

    def get_ik_nearst_weight(self):
        return self.ik_nearst_weight.copy()

    def set_iteration_params(self, num_samples=73, pos_eps=1e-8, rot_eps=1e-8):
        self._check_count(num_samples)
        if not all(np.isfinite(x) and x > 0 for x in (pos_eps, rot_eps)):
            raise ValueError("Tolerances must be positive and finite")
        self._samples, self._pos_eps, self._rot_eps = num_samples, pos_eps, rot_eps
        return True

    @staticmethod
    def _check_count(n):
        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("num_samples must be an integer >= 2")

    def _forward(self, qpos, stop, history):
        q = _joints(qpos, batch=True)
        q = q[..., : min(stop, 7)]
        origins = self._origins[:stop]
        steps = np.broadcast_to(origins, q.shape + (4, 4)).copy()
        steps[..., :3, :3] = origins[:, :3, :3] @ _rotation(2, q)
        t = self.world_to_base
        frames = []
        for i in range(min(stop, 7)):
            t = t @ steps[..., i, :, :]
            if history:
                frames.append(t)
        if stop == 8:
            t = t @ self.flange_to_ee @ self._tcp
        if not history:
            return t
        frames.append(t)
        return frames if q.ndim == 1 else np.stack(frames, axis=1)

    def get_all_fk_mat(self, qpos):
        """World poses of Link1 through Link7 and the TCP."""
        return self._forward(qpos, 8, True)

    def get_fk(self, qpos, index=-1):
        if not isinstance(index, (int, np.integer)) or not -1 <= index <= 6:
            raise ValueError("index must be -1 (TCP) or 0 through 6")
        return self._forward(qpos, 8 if index == -1 else index + 1, False)

    @staticmethod
    def _jacobian(frames):
        axes = frames[..., :7, :3, 2]
        arms = frames[..., 7, None, :3, 3] - frames[..., :7, :3, 3]
        return np.concatenate((np.cross(axes, arms), axes), axis=-1).swapaxes(-1, -2)

    def get_jacobian(self, qpos):
        return self._jacobian(np.asarray(self.get_all_fk_mat(qpos)))

    def get_null_space_direction(self, qpos):
        return np.linalg.svd(self.get_jacobian(_joints(qpos)))[2][-1]

    def get_null_space_velocity(self, qpos, preferred_velocity):
        j = self.get_jacobian(_joints(qpos))
        v = _joints(preferred_velocity)
        return v - np.linalg.pinv(j) @ (j @ v)

    def _branches(self, flange, q7, seed):
        """Generate geometric candidates for a vector of prescribed J7 angles."""
        p = self._origins[:, :3, 3]
        r = self._origins[:, :3, :3]
        r6 = flange[:3, :3] @ _rotation(2, -q7) @ r[6].T
        # Shoulder to Joint6, expressed in Link6.
        d = (flange[:3, 3] - p[0]) @ r6 - p[6]
        h = d[:, 2]
        length2 = np.sum(d * d, axis=1)
        c = p[5, 0]
        # Assuming exact right angles, in Link5 the same vector is
        # (A cos(q5)+c, -A sin(q5), B), where the second component is h.
        # A = a cos(q4) - upper_arm sin(q4) + b, B = -a sin(q4) - upper_arm cos(q4) - forearm.
        # Eliminate q5: (length2-A²-B²-c²)² = 4c²(A²-h²).
        # Substitute t=tan(q4/2), with coefficients in ascending order.
        u, v, middle = self._factors
        low, high = length2 + u + v, length2 + u - v
        poly = np.column_stack(
            (
                low**2,
                2 * middle * low,
                middle**2 + 2 * low * high,
                2 * middle * high,
                high**2,
            )
        )
        poly += h[:, None] ** 2 * self._axis_poly - self._offset_poly
        i, q4 = _quartic_real(poly)
        x, z = self._elbow(q4)
        xc = (length2[i] - x * x - z * z - c * c) / (2 * c)
        q5 = np.arctan2(-h[i] * np.sign(x), xc * np.sign(x))
        return self._finish_branches(r6[i], d[i], q4, q5, q7[i], xc, z, seed)

    def _branches_q5(self, flange, q5, seed):
        """Eliminate J7 by preserving the transverse radius in the flange frame."""
        p = self._origins[:, :3, 3]
        x, y, z = flange[:3, :3].T @ (flange[:3, 3] - p[0])
        e = p[6, 0]
        c = p[5, 0]
        rho2 = x * x + y * y
        # (U,V) = Rz(q7) (x,y). In Link6, d = (U-e, z-p7y, -V).
        # V=A sin(q5). Squared length determines U. Both are linear
        # in 1, cos(q4), sin(q4), so U²+V²=rho² gives another quartic.
        f0, fc, fs = self._factors
        const = rho2 + e * e + (z - p[6, 1]) ** 2 + f0
        u = (
            np.array([const + fc, fs, const - fc]) - 2 * c * np.cos(q5) * self._arm_poly
        ) / (2 * e)
        v = np.sin(q5) * self._arm_poly
        poly = (
            np.convolve(u, u)
            + np.convolve(v, v)
            - rho2 * np.convolve(self._den, self._den)
        )
        _, q4 = _quartic_real(poly[None, :])
        return self._recover_q7(flange, q4, np.full_like(q4, q5), seed)

    def _elbow(self, q4):
        p = self._origins[:, :3, 3]
        a, b = p[3, 0], p[4, 0]
        upper, fore = -p[2, 1], -p[4, 1]
        ca, sa = np.cos(q4), np.sin(q4)
        return a * ca - upper * sa + b, -a * sa - upper * ca - fore

    def _wrist_circle(self, flange, q4):
        p = self._origins[:, :3, 3]
        x, y, z = flange[:3, :3].T @ (flange[:3, 3] - p[0])
        arm, depth = self._elbow(q4)
        e, c = p[6, 0], p[5, 0]
        rho2 = x * x + y * y
        center = (rho2 + e * e + (z - p[6, 1]) ** 2 - arm**2 - depth**2 - c * c) / (
            2 * e
        )
        return x, y, arm, depth, center, c / e

    def _branches_q4(self, flange, q4, seed, config=None):
        """With J4 fixed the wrist circle reduces to a quadratic in A cos(J5)."""
        x, y, arm, _, center, ratio = self._wrist_circle(flange, q4)
        # U=center-ratio*X, V²=A²-X². Use the stable quadratic formula.
        a = 1 - ratio**2
        b = ratio * center
        c = x * x + y * y - center**2 - arm**2
        disc = b * b - a * c
        if disc < -1e-14:
            return np.empty((0, 7))
        if abs(arm) < 1e-12:
            # X=0. J5 is free in the radial equation. Preserve its seed
            # magnitude while respecting the requested sign of sin(J5).
            if config is not None and b * config.root < -1e-12:
                return np.empty((0, 7))
            angle = seed[4]
            if config is not None and np.sin(angle) * config.wrist < 0:
                angle = -angle
            q5 = np.array([angle])
        else:
            big = -b - np.copysign(np.sqrt(max(disc, 0)), b)
            roots = np.array([big / a, c / big]) if big else np.array([0.0])
            if config is not None:
                # The vertex separates the minus and plus roots. A repeated
                # root belongs to both branches.
                if disc <= 0:
                    roots = np.array([-b / a])
                elif config.root > 0:
                    roots = roots.max(keepdims=True)
                else:
                    roots = roots.min(keepdims=True)
            cos5 = roots / arm
            cos5 = cos5[abs(cos5) <= 1 + 1e-9]
            angle = np.arccos(np.clip(cos5, -1, 1))
            q5 = (
                np.concatenate((angle, -angle))
                if config is None
                else config.wrist * angle
            )
        rows = self._recover_q7(flange, np.full_like(q5, q4), q5, seed)
        if config is not None:
            rows = rows[config.shoulder * np.sin(rows[:, 1]) >= -1e-12]
        return rows

    def _recover_q7(self, flange, q4, q5, seed):
        x, y, arm, depth, center, ratio = self._wrist_circle(flange, q4)
        xc = arm * np.cos(q5)
        u = center - ratio * xc
        v = arm * np.sin(q5)
        q7 = np.arctan2(v, u) - np.arctan2(y, x)
        if x * x + y * y < 1e-24:
            q7.fill(seed[6])
        r6 = flange[:3, :3] @ _rotation(2, -q7) @ self._origins[6, :3, :3].T
        p = self._origins[:, :3, 3]
        d = (flange[:3, 3] - p[0]) @ r6 - p[6]
        return self._finish_branches(r6, d, q4, q5, q7, xc, depth, seed)

    def _finish_branches(self, r6, d, q4, q5, q7, xc, z, seed):
        r = self._origins[:, :3, :3]
        c = self._origins[5, 0, 3]
        before6 = np.column_stack((xc + c, d[:, 2], z)) @ r[5]
        q6 = np.arctan2(before6[:, 1], before6[:, 0]) - np.arctan2(d[:, 1], d[:, 0])
        r5 = r6 @ _rotation(2, -q6) @ r[5].T
        r3 = r5 @ _rotation(2, -q5) @ r[4].T @ _rotation(2, -q4) @ r[3].T
        # Shoulder rotation is Rz(q1) Ry(-q2) Rz(q3).
        s = r[0].T @ r3
        q1 = np.arctan2(-s[:, 1, 2], -s[:, 0, 2])
        q2 = np.arctan2(np.hypot(s[:, 0, 2], s[:, 1, 2]), s[:, 2, 2])
        # Extract the well-conditioned sum near q2=0, difference near pi.
        sign = np.where(s[:, 2, 2] >= 0, 1.0, -1.0)
        coupled = np.arctan2(
            s[:, 1, 0] - sign * s[:, 0, 1], s[:, 0, 0] + sign * s[:, 1, 1]
        )
        # For negative sign the first column is reversed.
        coupled = np.where(sign > 0, coupled, coupled + np.pi)
        q3 = sign * (coupled - q1)
        first = np.column_stack((q1, q2, q3, q4, q5, q6, q7))
        second = first.copy()
        second[:, [0, 2]] += np.pi
        second[:, 1] *= -1
        candidates = np.vstack((first, second))
        # At q2=0 only q1+q3 is observable. Keep the original branches
        # as well for near-singular targets with tight tolerances.
        singular = q2 < 1e-8
        if np.any(singular):
            extra = self._split_shoulder(first[singular], coupled[singular], seed)
            candidates = np.vstack((candidates, extra))
        return candidates

    def _split_shoulder(self, rows, total, seed):
        lo, hi = self.lower_position_limits, self.upper_position_limits
        start = np.ceil((lo[0] + lo[2] - total) / TAU)
        end = np.floor((hi[0] + hi[2] - total) / TAU)
        # The constrained cost is convex in the sum. Test the adjacent
        # multiples of 2pi around the independently clipped optimum.
        center = (np.clip(seed, lo, hi)[[0, 2]].sum() - total) / TAU
        turns = np.clip(
            np.floor(center)[:, None] + [0, 1], start[:, None], end[:, None]
        )
        sums = (total[:, None] + TAU * turns).ravel()
        result = np.repeat(rows, 2, axis=0)
        w1, w3 = self.ik_nearst_weight[[0, 2]] ** 2
        share = w3 / (w1 + w3) if w1 + w3 else 0.5
        ideal = seed[0] + share * (sums - seed[0] - seed[2])
        result[:, 0] = np.clip(
            ideal, np.maximum(lo[0], sums - hi[2]), np.minimum(hi[0], sums - lo[2])
        )
        result[:, 1] = 0.0
        result[:, 2] = sums - result[:, 0]
        return result

    def _map_limits(self, q, seed):
        lo, hi = self.lower_position_limits, self.upper_position_limits
        # Allow slight roundoff at a bound. Clipped candidates still require FK verification.
        k = np.clip(
            np.rint((seed - q) / TAU),
            np.ceil((lo - q - 1e-4) / TAU),
            np.floor((hi - q + 1e-4) / TAU),
        )
        mapped = q + TAU * k
        valid = np.all((mapped >= lo - 1e-4) & (mapped <= hi + 1e-4), axis=1)
        return np.clip(mapped[valid], lo, hi)

    def _correct(self, q, target, fixed, iterations):
        """Damped differential IK using the actual URDF including rounded RPY."""
        lo, hi = self.lower_position_limits, self.upper_position_limits
        for step in range(iterations + 1):
            frames = self.get_all_fk_mat(q)
            actual = frames[:, 7]
            dp = target[:3, 3] - actual[:, :3, 3]
            dr = target[:3, :3] @ actual[:, :3, :3].transpose(0, 2, 1)
            skew = dr - dr.transpose(0, 2, 1)
            axis = skew[:, [2, 0, 1], [1, 2, 0]] / 2
            sine = np.linalg.norm(axis, axis=1)
            angle = np.arctan2(sine, (np.trace(dr, axis1=1, axis2=2) - 1) / 2)
            ok = (np.linalg.norm(dp, axis=1) <= self._pos_eps) & (
                angle <= self._rot_eps
            )
            if ok.all() or step == iterations:
                return q[ok]
            j = self._jacobian(frames)
            if fixed:
                j[:, :, 6] = 0
            error = np.column_stack(
                (dp, axis * (angle / np.maximum(sine, 1e-15))[:, None])
            )
            jt = j.transpose(0, 2, 1)
            damping = 1e-14 if fixed else 1e-7
            dq = (jt @ np.linalg.solve(j @ jt + damping * np.eye(6), error[..., None]))[
                ..., 0
            ]
            dq[ok] = 0
            q = np.clip(
                q + dq / np.maximum(1, np.max(abs(dq), axis=1, keepdims=True) / 0.5),
                lo,
                hi,
            )

    def _nearest(self, q, seed):
        if not len(q):
            return False, None
        cost = np.linalg.norm((q - seed) * self.ik_nearst_weight, axis=1)
        return True, q[cost.argmin()].copy()

    def _flange(self, target):
        return (
            np.linalg.inv(self.world_to_base)
            @ target
            @ np.linalg.inv(self.flange_to_ee @ self._tcp)
        )

    def _matches(self, q, target):
        actual = self.get_fk(q)
        dp = actual[..., :3, 3] - target[:3, 3]
        dr = actual[..., :3, :3] - target[:3, :3]
        return (np.sum(dp * dp, axis=-1) <= self._pos_eps**2) & (
            np.sum(dr * dr, axis=(-2, -1))
            <= 8 * np.sin(min(self._rot_eps, np.pi) / 2) ** 2
        )

    def _solve_samples(self, flange, target, seed, samples, analytical):
        candidates = self._branches(flange, samples, seed)
        return self._select(candidates, target, seed, analytical)

    def _select(self, candidates, target, seed, analytical=True):
        q = self._map_limits(candidates, seed)
        if not len(q):
            return False, None
        # Most targets need just one FK check, even with hundreds of branches.
        best = self._nearest(q, seed)[1]
        if self._matches(best, target):
            return True, best
        if analytical:
            return self._nearest(q[self._matches(q, target)], seed)
        return self._nearest(self._correct(q, target, True, 4), seed)

    def get_q4_intervals(self, target_pose):
        """Closed J4 intervals for geometric reachability, before other joint limits.

        Boundaries occur at quadratic tangency or X=+/-A. Classify one
        interior point per algebraic cell and keep isolated boundary points.
        """
        flange = self._flange(_pose(target_pose))
        p = self._origins[:, :3, 3]
        x, y, z = flange[:3, :3].T @ (flange[:3, 3] - p[0])
        if np.linalg.norm([x, y, z]) > self._reach + 1e-12:
            return []
        rho = np.hypot(x, y)
        e = p[6, 0]
        k = p[5, 0] / e
        a = 1 - k * k
        # C, A in the basis [1, cos(q4), sin(q4)].
        f0, fc, fs = self._factors
        C = np.array([rho * rho + e * e + (z - p[6, 1]) ** 2 + f0, fc, fs / 2]) / (
            2 * e
        )
        A = np.array([p[4, 0], p[3, 0], p[2, 1]])
        num = np.array([C[0] + C[1], 2 * C[2], C[0] - C[1]])
        poly = np.convolve(num, num) + a * (
            np.convolve(self._arm_poly, self._arm_poly)
            - rho**2 * np.convolve(self._den, self._den)
        )
        _, angles = _quartic_real(poly[None, :])
        cuts = list(angles)
        # At X=+/-A the radial equation factors as C-/+kA = +/-rho.
        for line in (C - k * A, C + k * A):
            phase = np.arctan2(line[2], line[1])
            radius = np.hypot(line[1], line[2])
            for value in (rho, -rho):
                cosine = (value - line[0]) / radius
                if abs(cosine) <= 1 + 1e-13:
                    angle = np.arccos(np.clip(cosine, -1, 1))
                    cuts.extend([phase - angle, phase + angle])
        lo, hi = self.lower_position_limits[3], self.upper_position_limits[3]
        bounds = [lo, hi]
        for angle in cuts:
            for n in range(
                int(np.ceil((lo - angle) / TAU)), int(np.floor((hi - angle) / TAU)) + 1
            ):
                bounds.append(angle + n * TAU)
        bounds = np.unique(bounds)

        def feasible(q):
            basis = np.array([np.ones_like(q), np.cos(q), np.sin(q)])
            center = C @ basis
            arm = abs(A @ basis)
            vertex = np.clip(-k * center / a, -arm, arm)
            # The convex quadratic must cross zero on [-|A|,|A|].
            minimum = (
                a * vertex**2 + 2 * k * center * vertex + rho**2 - center**2 - arm**2
            )
            maximum = rho**2 - (abs(center) - abs(k) * arm) ** 2
            return (minimum <= 1e-13) & (maximum >= -1e-13)

        points = feasible(bounds)
        cells = feasible((bounds[1:] + bounds[:-1]) / 2)
        intervals = []
        for i, left in enumerate(bounds):
            span = i < len(cells) and cells[i]
            if not (points[i] or span):
                continue
            right = bounds[i + 1] if span else left
            if intervals and left <= intervals[-1][1] + 1e-12:
                intervals[-1] = (intervals[-1][0], float(right))
            else:
                intervals.append((float(left), float(right)))
        return intervals

    def get_feasible_q4_intervals(
        self, target_pose, configuration, *, tolerance=1e-6, max_cells=32768
    ):
        """Bound J4 feasibility under all seven limits on the specified branch.

        Only the signs are used. tolerance controls the minimum subdivision
        size in radians. Uncertain cells are retained when the budget runs out.
        """
        from diana_intervals import feasible_intervals

        if not isinstance(configuration, Diana7Configuration):
            raise TypeError("Expected Diana7Configuration")
        return feasible_intervals(
            self, _pose(target_pose), configuration, tolerance, max_cells
        )

    def get_configuration(self, qpos):
        """Extract the J4 parameter and three discrete signs. Ties map to +1."""
        q = _joints(qpos)
        arm, _ = self._elbow(q[3])
        p = self._origins[:, :3, 3]
        # U is the shoulder-to-flange projection on Link6's x axis.
        frames = self.get_all_fk_mat(q)
        U = frames[5][:3, 0] @ (frames[6][:3, 3] - frames[0][:3, 3])
        # At a root, (1-k²)X+kC = X+kU = +/-sqrt(discriminant).
        derivative = arm * np.cos(q[4]) + p[5, 0] / p[6, 0] * U

        def sign(x):
            return -1 if x < 0 else 1

        return Diana7Configuration(
            sign(np.sin(q[1])), sign(derivative), sign(np.sin(q[4])), float(q[3])
        )

    def solve_configuration(self, target_pose, configuration, joint_seed):
        """Recover a prescribed J4 branch without sampling or numerical IK."""
        if not isinstance(configuration, Diana7Configuration):
            raise TypeError("Expected Diana7Configuration")
        target, seed = _pose(target_pose), _joints(joint_seed)
        q4 = configuration.redundancy
        lo, hi = self.lower_position_limits, self.upper_position_limits
        if not lo[3] <= q4 <= hi[3]:
            return False, None
        rows = self._branches_q4(
            self._flange(target), q4, np.clip(seed, lo, hi), configuration
        )
        seed = seed.copy()
        seed[3] = q4
        return self._select(rows, target, seed)

    def solve_q4(self, target_pose, q4, joint_seed):
        """Solve at fixed J4 using only a quadratic and angle recovery."""
        return self._fixed_arm(target_pose, joint_seed, 3, q4, self._branches_q4)

    def solve_q5(self, target_pose, q5, joint_seed):
        """Solve at fixed J5 using a quartic, without iteration or sampling."""
        return self._fixed_arm(target_pose, joint_seed, 4, q5, self._branches_q5)

    def _fixed_arm(self, target_pose, joint_seed, index, angle, branches):
        target, seed = _pose(target_pose), _joints(joint_seed).copy()
        if not np.isscalar(angle) or not np.isfinite(angle):
            raise ValueError(f"q{index + 1} must be a finite angle")
        lo, hi = self.lower_position_limits, self.upper_position_limits
        if not lo[index] <= angle <= hi[index]:
            return False, None
        seed[index] = angle
        start = np.clip(seed, lo, hi)
        if self._matches(start, target):
            return True, start
        return self._select(branches(self._flange(target), angle, start), target, seed)

    def solve_q7(self, target_pose, q7, joint_seed, *, analytical=False):
        """Solve at a physical J7 angle. analytical=True disables iterative IK."""
        target, seed = _pose(target_pose), _joints(joint_seed)
        if not np.isscalar(q7) or not np.isfinite(q7):
            raise ValueError("q7 must be a finite angle")
        if not self.lower_position_limits[6] <= q7 <= self.upper_position_limits[6]:
            return False, None
        seed = seed.copy()
        seed[6] = q7
        start = np.clip(
            seed[None], self.lower_position_limits, self.upper_position_limits
        )
        if self._matches(start[0], target):
            return True, start[0].copy()
        ok, q = self._solve_samples(
            self._flange(target), target, seed, np.array([q7]), analytical
        )
        if ok or analytical:
            return ok, q
        return self._nearest(self._correct(start, target, True, 30), seed)

    def get_ik(
        self, target_pose, joint_seed, num_samples=None, search_mode="continuous"
    ):
        """Return (success, q) or (False, None) for a world TCP target."""
        target, seed = _pose(target_pose), _joints(joint_seed)
        n = self._samples if num_samples is None else num_samples
        self._check_count(n)
        if search_mode not in ("continuous", "global", "analytical", "closed_form"):
            raise ValueError("Unknown search_mode")
        lo, hi = self.lower_position_limits, self.upper_position_limits
        start = np.clip(seed[None], lo, hi)
        flange = self._flange(target)
        if (
            np.linalg.norm(flange[:3, 3] - self._origins[0, :3, 3])
            > self._reach + self._pos_eps
        ):
            return False, None
        if search_mode == "continuous":
            local = self._correct(start, target, False, 8)
            if len(local):
                return True, local[0].copy()
        elif self._matches(start[0], target):
            return True, start[0].copy()
        if search_mode == "closed_form":
            # Compare the three exact parameterizations through the clipped seed.
            candidates = np.vstack(
                (
                    self._branches(flange, start[:, 6], seed),
                    self._branches_q5(flange, start[0, 4], start[0]),
                    self._branches_q4(flange, start[0, 3], start[0]),
                )
            )
            return self._select(candidates, target, seed)
        analytical = search_mode == "analytical"
        grid = np.linspace(lo[6], hi[6], n)
        samples = np.append(grid, start[0, 6])
        ok, q = self._solve_samples(flange, target, seed, samples, analytical)
        if not ok and hi[6] > lo[6]:
            return self._solve_samples(
                flange, target, seed, (grid[:-1] + grid[1:]) / 2, analytical
            )
        return ok, q
