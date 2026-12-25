"""Agile Diana 7 kinematics in metres and radians."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from _diana_geometry import (
    _harmonic_roots,
    _quartic_real,
    _rotation,
    _shoulder_cuts,
    _shoulder_pair,
    _shoulder_phase,
)
from _diana_nearest import NearestIK, nearest_ik
from diana_intervals import (
    BRANCHES,
    JointPath,
    Q4Intervals,
    Q4Path,
    Q4Sweep,
    _validate_start,
    feasible_intervals,
    sweep_q4,
    trace_q4,
)

TAU = 2 * np.pi


@dataclass(frozen=True)
class Diana7Configuration:
    """J4 in radians and the signs of sin(J2), the quadratic root and sin(J5)."""

    shoulder: int
    root: int
    wrist: int
    redundancy: float

    @property
    def signs(self) -> tuple[int, int, int]:
        """Discrete branch key, independent of the J4 parameter."""
        return self.shoulder, self.root, self.wrist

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


_IDENTITY = np.eye(4)


def _pose(t):
    t = np.asarray(t, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or abs(t[3] - _IDENTITY[3]).max() > 1e-10
        or abs(t[:3, :3].T @ t[:3, :3] - _IDENTITY[:3, :3]).max() > 1e-8
        or np.linalg.det(t[:3, :3]) < 0
    ):
        raise ValueError("Expected a finite rigid transform of shape (4,4)")
    return t.copy()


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
        if q.ndim == 1:
            steps = origins.copy()
            steps[:, :3, :3] = origins[:, :3, :3] @ _rotation(2, q)
        else:
            # Store each joint's poses together for the cumulative products.
            # Rz only changes the first two columns of a link transform.
            steps = np.broadcast_to(origins[:, None], q.T.shape + (4, 4)).copy()
            c, s = np.cos(q.T)[..., None], np.sin(q.T)[..., None]
            x, y = origins[:, None, :3, 0], origins[:, None, :3, 1]
            steps[..., :3, 0] = c * x + s * y
            steps[..., :3, 1] = c * y - s * x
        t = self.world_to_base
        frames = []
        for step in steps:
            t = t @ step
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

    def _q7_polynomial(self, flange, q7):
        """Coefficients and wrist data for each prescribed J7 angle."""
        p = self._origins[:, :3, 3]
        r = self._origins[:, :3, :3]
        r6 = flange[:3, :3] @ _rotation(2, -q7) @ r[6].T
        # Shoulder to Joint6, expressed in Link6.
        d = (flange[:3, 3] - p[0]) @ r6 - p[6]
        h = d[:, 2]
        length2 = np.sum(d * d, axis=1)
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
        return poly, (r6, d, length2)

    def _q7_wrist(self, data, q7, i, q4):
        r6, d, length2 = data
        c = self._origins[5, 0, 3]
        x, z = self._elbow(q4)
        xc = (length2[i] - x * x - z * z - c * c) / (2 * c)
        q5 = np.arctan2(-d[i, 2] * np.sign(x), xc * np.sign(x))
        r5, q6 = self._link5(r6[i], d[i], xc, z)
        return r5, q4, q5, q6, q7[i]

    def _branches(self, flange, q7, seed):
        """Generate geometric candidates for a vector of prescribed J7 angles."""
        poly, data = self._q7_polynomial(flange, q7)
        i, q4 = _quartic_real(poly)
        rows = self._shoulder_branches(*self._q7_wrist(data, q7, i, q4), seed)
        _, d, _ = data
        if len(q7) == 1 and abs(d[0, 2]) < 1e-12:
            # At A=0 the quartic loses the free J5 angle. Solve A=0
            # directly and retain roots satisfying U=C at this physical J7.
            p = self._origins[:, :3, 3]
            for angle in _harmonic_roots(p[4, 0], p[3, 0], p[2, 1]):
                center = self._wrist_circle(flange, angle)[4]
                if abs(d[0, 0] + p[6, 0] - center) < 1e-11:
                    extra = self._branches_q4(flange, angle, seed)
                    extra[:, 6] = q7[0]
                    rows = np.vstack((rows, extra))
        return rows

    def _q5_polynomial(self, flange, q5):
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
        if rho2 < 1.0e-24:
            # The transverse circle shrinks to a point. U=0 is a first
            # harmonic in J4, while J7 is free. Avoid a repeated quartic.
            return None, _harmonic_roots(u[0] + u[2], u[0] - u[2], u[1])
        v = np.sin(q5) * self._arm_poly
        return (
            np.convolve(u, u)
            + np.convolve(v, v)
            - rho2 * np.convolve(self._den, self._den)
        ), None

    def _branches_q5(self, flange, q5, seed):
        poly, free = self._q5_polynomial(flange, q5)
        if free is not None:
            if not len(free):
                return np.empty((0, 7))
            return np.vstack([self._free_q7(flange, angle, q5, seed) for angle in free])
        _, q4 = _quartic_real(poly[None, :])
        return self._recover_q7(flange, q4, np.full_like(q4, q5), seed)

    def _seed_quartics(self, flange, start):
        """Solve the J7 and J5 quartics in one batch, sharing shoulder recovery."""
        q7 = start[6:7]
        poly, data = self._q7_polynomial(flange, q7)
        _, d, _ = data
        other, free = self._q5_polynomial(flange, start[4])
        if free is not None or abs(d[0, 2]) < 1.0e-12:
            # Either free wrist axis requires a separate singular treatment.
            return np.vstack(
                (
                    self._branches(flange, q7, start),
                    self._branches_q5(flange, start[4], start),
                )
            )
        i, roots = _quartic_real(np.vstack((poly, other)))
        fixed7 = i == 0
        wrist7 = self._q7_wrist(data, q7, i[fixed7], roots[fixed7])
        q4 = roots[~fixed7]
        q5 = np.full_like(q4, start[4])
        r5, q6, q7 = self._wrist_frame(flange, q4, q5, start)
        wrist5 = (r5, q4, q5, q6, q7)
        combined = (np.concatenate(pair) for pair in zip(wrist7, wrist5, strict=True))
        return self._shoulder_branches(*combined, start)

    def _q4_from_q6(self, flange, q6):
        """Both possible J4 angles at a prescribed J6, modulo one turn."""
        p = self._origins[:, :3, 3]
        x, y, z = flange[:3, :3].T @ (flange[:3, 3] - p[0])
        c, e = p[5, 0], p[6, 0]
        k = c / e
        Z = z - p[6, 1]
        co, si = np.cos(q6), np.sin(q6)
        # Eliminating X between the two planar rotation equations gives
        # (1-k cos6) B - sin6 C + sin6 (e-ck) - (cos6-k) Z = 0.
        # Both B and C are first harmonics in J4.
        f0, fc, fs = self._factors
        f = 1 - k * co
        g = si / (2 * e)
        offset = (
            f * p[4, 1]
            - g * (x * x + y * y + e * e + Z * Z + f0)
            + si * (e - c * k)
            - (co - k) * Z
        )
        cos4 = f * p[2, 1] - g * fc
        sin4 = -f * p[3, 0] - g * fs / 2
        return _harmonic_roots(offset, cos4, sin4)

    def _branches_q6(self, flange, q6, seed):
        q4 = self._q4_from_q6(flange, q6)
        if not len(q4):
            return np.empty((0, 7))
        p = self._origins[:, :3, 3]
        x, y, A, B, C, k = self._wrist_circle(flange, q4)
        c, e = p[5, 0], p[6, 0]
        Z = flange[:3, 2] @ (flange[:3, 3] - p[0]) - p[6, 1]
        co, si = np.cos(q6), np.sin(q6)
        # Solve (co-k) X = e-C-c co+B si and si X = Z-c si-B co
        # together. The denominator is at least (1-|k|)^2.
        X = ((co - k) * (e - C - c * co + B * si) + si * (Z - c * si - B * co)) / (
            (co - k) ** 2 + si**2
        )
        free = (abs(A) < 1e-12) | (x * x + y * y < 1e-24)
        extra = [self._branches_q4(flange, a, seed) for a in q4[free]]
        ratio = X / np.where(free, 1.0, A)
        valid = (abs(ratio) <= 1 + 1e-9) & ~free
        angle = np.arccos(np.clip(ratio[valid], -1, 1))
        q5 = np.concatenate((angle, -angle))
        idx = np.flatnonzero(valid)
        idx = np.concatenate((idx, idx))
        q4 = q4[idx]
        q7 = np.arctan2(A[idx] * np.sin(q5), C[idx] - k * X[idx]) - np.arctan2(y, x)
        r = self._origins[:, :3, :3]
        r5 = flange[:3, :3] @ _rotation(2, -q7) @ r[6].T @ _rotation(2, -q6) @ r[5].T
        rows = self._shoulder_branches(r5, q4, q5, np.full_like(q4, q6), q7, seed)
        if extra:
            rows = np.vstack([rows, *extra])
            rows[:, 5] = q6
        return rows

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
        # Keep the scalar and vector evaluations identical. Scalar pow
        # and array squaring can differ by an ulp, amplified at a double root.
        Z = z - p[6, 1]
        center = (rho2 + e * e + Z * Z - arm * arm - depth * depth - c * c) / (2 * e)
        return x, y, arm, depth, center, c / e

    def _wrist_quadratic(self, flange, q4):
        x, y, arm, _, center, ratio = self._wrist_circle(flange, q4)
        # U=center-ratio*X, V²=A²-X².
        a = 1 - ratio * ratio
        b = ratio * center
        c = x * x + y * y - center * center - arm * arm
        return x * x + y * y, arm, a, b, c, b * b - a * c

    def _branches_q4(self, flange, q4, seed, config=None):
        """With J4 fixed the wrist circle reduces to a quadratic in A cos(J5)."""
        rho2, arm, a, b, c, disc = self._wrist_quadratic(flange, q4)
        if disc < -1e-14:
            return np.empty((0, 7))
        if rho2 < 1e-24 and abs(arm) >= 1e-12:
            # rho=0 implies V=0. Use J5=0 or pi exactly to avoid losing
            # accuracy at the endpoints of acos; J7 is now free.
            q5 = 0.0 if b * arm >= 0 else np.pi
            if config is not None and config.root * arm * np.cos(q5) < 0:
                return np.empty((0, 7))
            rows = self._free_q7(flange, q4, q5, seed)
        elif abs(arm) < 1e-12:
            # X=0 leaves J5 free. A legal seed J5 can still put J1..3
            # outside their limits. Partition the free turn at every
            # shoulder-limit crossing before choosing representatives.
            if config is not None and b * config.root < -1e-12:
                return np.empty((0, 7))
            q5 = self._free_q5(flange, q4, seed, config)
            rows = self._recover_q7(flange, np.full_like(q5, q4), q5, seed)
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

    def _free_q5(self, flange, q4, seed, config):
        # At A=0, J6 and J7 do not depend on J5. The shoulder matrix is
        # L Rz(-q5) R. Every entry is a constant plus a first harmonic.
        r5, _, _ = self._wrist_frame(flange, np.array([q4]), np.zeros(1), seed)
        r = self._origins[:, :3, :3]
        left = r[0].T @ r5[0]
        right = r[4].T @ _rotation(2, -q4) @ r[3].T
        angles = self._free_angles(left, right, 4, seed)
        if config is not None:
            angles = angles[config.wrist * np.sin(angles) >= -1e-12]
        return angles

    def _free_q7(self, flange, q4, q5, seed):
        # Shoulder-to-flange lies along the flange z axis, so d and J6
        # are independent of J7. Factor Rz(-q7) out of the shoulder.
        r = self._origins[:, :3, :3]
        _, q6, _ = self._wrist_frame(flange, np.array([q4]), np.array([q5]), seed)
        tail = r[6].T @ _rotation(2, -q6[0]) @ r[5].T
        right = tail @ _rotation(2, -q5) @ r[4].T @ _rotation(2, -q4) @ r[3].T
        q7 = self._free_angles(r[0].T @ flange[:3, :3], right, 6, seed)
        r5 = flange[:3, :3] @ _rotation(2, -q7) @ tail
        return self._shoulder_branches(
            r5,
            np.full_like(q7, q4),
            np.full_like(q7, q5),
            np.full_like(q7, q6[0]),
            q7,
            seed,
        )

    def _free_angles(self, left, right, index, seed):
        cuts = _shoulder_cuts(
            left, right, self.lower_position_limits, self.upper_position_limits
        )
        lo, hi = self.lower_position_limits[index], self.upper_position_limits[index]
        edges = np.unique(
            np.remainder([0, np.pi, lo, hi, seed[index], -seed[index], *cuts], TAU)
        )
        return np.r_[edges, (edges + np.r_[edges[1:], TAU]) / 2]

    def _recover_q7(self, flange, q4, q5, seed):
        r5, q6, q7 = self._wrist_frame(flange, q4, q5, seed)
        return self._shoulder_branches(r5, q4, q5, q6, q7, seed)

    def _wrist_frame(self, flange, q4, q5, seed):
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
        r5, q6 = self._link5(r6, d, xc, depth)
        return r5, q6, q7

    def _link5(self, r6, d, xc, z):
        r = self._origins[:, :3, :3]
        c = self._origins[5, 0, 3]
        before6 = np.column_stack((xc + c, d[:, 2], z)) @ r[5]
        q6 = np.arctan2(before6[:, 1], before6[:, 0]) - np.arctan2(d[:, 1], d[:, 0])
        r5 = r6 @ _rotation(2, -q6) @ r[5].T
        return r5, q6

    def _shoulder_branches(self, r5, q4, q5, q6, q7, seed, *, shoulder=None):
        r = self._origins[:, :3, :3]
        r3 = r5 @ _rotation(2, -q5) @ r[4].T @ _rotation(2, -q4) @ r[3].T
        # Shoulder rotation is Rz(q1) Ry(-q2) Rz(q3).
        s = r[0].T @ r3
        q1 = np.arctan2(-s[:, 1, 2], -s[:, 0, 2])
        q2 = np.arctan2(np.hypot(s[:, 0, 2], s[:, 1, 2]), s[:, 2, 2])
        # Extract the well-conditioned sum near q2=0, difference near pi.
        coupled, sign = _shoulder_phase(s)
        q3 = sign * (coupled - q1)
        first = np.column_stack((q1, q2, q3, q4, q5, q6, q7))
        second = first.copy()
        second[:, [0, 2]] += np.pi
        second[:, 1] *= -1
        candidates = np.vstack((first, second))
        # At either pole only J1 +/- J3 is observable. Preserve both
        # original rows too, for near-singular targets with tight tolerances.
        singular = np.abs(np.sin(q2)) < 1e-8
        if not singular.any():
            if shoulder is None:
                return candidates
            index = np.arange(len(q2))
            return index, candidates[index + (shoulder < 0) * len(index)]
        phase, pole = coupled[singular], sign[singular]
        q1, q3, feasible = _shoulder_pair(
            self.lower_position_limits,
            self.upper_position_limits,
            self.ik_nearst_weight,
            seed,
            phase,
            pole,
            np.zeros_like(phase),
            turn_tol=min(self._rot_eps, 1e-8),
        )
        extra = np.repeat(first[singular][feasible], 2, axis=0)
        extra[:, 0] = q1[feasible].ravel()
        extra[:, 1] = np.repeat(np.where(pole[feasible] > 0, 0.0, np.pi), 2)
        extra[:, 2] = q3[feasible].ravel()
        candidates = np.vstack((candidates, extra))
        if shoulder is not None:
            # At a pole both shoulder signs may be legal and the weighted
            # split adds two winding choices. Retain the input row for each.
            index = np.arange(len(q2))
            owners = np.concatenate(
                (index, index, np.repeat(index[singular][feasible], 2))
            )
            keep = shoulder[owners] * np.sin(candidates[:, 1]) >= -1e-12
            return owners[keep], candidates[keep]
        return candidates

    def _lift_angles(self, q, seed):
        lo, hi = self.lower_position_limits, self.upper_position_limits
        # Respect exact periodic representatives first. Extending the bounds
        # here could select a closer but invalid turn on multi-turn joints.
        first = np.ceil((lo - q) / TAU)
        last = np.floor((hi - q) / TAU)
        nearest = np.rint((seed - q) / TAU)
        # If no turn fits, keep the one closest to the interval solely for
        # the subsequent roundoff check, FK verification or IK correction.
        k = np.where(
            first <= last,
            np.clip(nearest, first, last),
            np.rint(((lo + hi) * 0.5 - q) / TAU),
        )
        return q + TAU * k

    def _map_limits(self, q, seed, *, return_mask=False):
        lo, hi = self.lower_position_limits, self.upper_position_limits
        mapped = self._lift_angles(q, seed)
        valid = np.all((mapped >= lo - 1e-4) & (mapped <= hi + 1e-4), axis=1)
        clipped = np.clip(mapped[valid], lo, hi)
        return (clipped, valid) if return_mask else clipped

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
        return self._geometric_intervals(self._flange(_pose(target_pose)))

    def _geometric_intervals(self, flange):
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
    ) -> Q4Intervals:
        """Bound J4 feasibility under all seven limits on the specified branch.

        Only the signs are used. tolerance controls the minimum subdivision
        size in radians. Uncertain cells are retained when the budget runs out.
        """
        if not isinstance(configuration, Diana7Configuration):
            raise TypeError("Expected Diana7Configuration")
        return feasible_intervals(
            self, _pose(target_pose), (configuration.signs,), tolerance, max_cells
        )[configuration.signs]

    def get_all_feasible_q4_intervals(
        self, target_pose, *, tolerance=1e-6, max_cells=32768
    ) -> dict[tuple[int, int, int], Q4Intervals]:
        """All eight branches keyed by (shoulder, root, wrist). max_cells is per branch."""
        return feasible_intervals(
            self, _pose(target_pose), BRANCHES, tolerance, max_cells
        )

    @staticmethod
    def _check_mode(search_mode):
        if search_mode not in (
            "continuous",
            "global",
            "analytical",
            "closed_form",
            "interval",
            "nearest",
        ):
            raise ValueError("Unknown search_mode")

    def trace_tcp(
        self,
        qpos,
        targets,
        *,
        search_mode="continuous",
        close_loop=False,
        max_joint_step=0.1,
    ) -> JointPath:
        """Follow N world TCP poses in order. The returned path starts with qpos.

        For a closed loop the final target must match FK(qpos). Bias the seed
        toward qpos over the remaining samples and require the exact initial
        joint vector at the end. On IK or step failure keep the verified prefix.
        Only the supplied samples are checked, without interpolation.
        """
        start = _joints(qpos)
        _validate_start(self, start, max_joint_step)
        self._check_mode(search_mode)
        poses = np.asarray(targets, dtype=float)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0:
            raise ValueError("Expected nonempty TCP targets of shape (N, 4, 4)")
        if close_loop and not self._matches(start, _pose(poses[-1])):
            raise ValueError("Closing target must match the initial TCP pose")
        path = np.empty((len(poses) + 1, 7))
        path[0] = start
        for i, target in enumerate(poses):
            previous = path[i]
            remaining = len(poses) - i
            if close_loop and remaining == 1:
                row = start
            else:
                seed = previous
                if close_loop:
                    seed = previous + (start - previous) / remaining
                ok, row = self.get_ik(target, seed, search_mode=search_mode)
                if not ok:
                    return JointPath(path[: i + 1].copy(), "ik")
            if np.max(abs(row - previous)) > max_joint_step:
                return JointPath(path[: i + 1].copy(), "step")
            path[i + 1] = row
        return JointPath(path, "reached")

    def trace_q4(
        self, qpos, q4_goal, *, max_joint_step=0.03, max_points=4096, tolerance=1e-6
    ) -> Q4Path:
        """Trace one fixed-TCP branch to the goal or the first feasibility boundary.

        The maximum per-joint change between returned samples is in radians.
        Inspect result.reached and result.reason before using a partial path.
        """
        return trace_q4(
            self, _joints(qpos), q4_goal, max_joint_step, max_points, tolerance
        )

    def get_q4_sweep(
        self, qpos, *, max_joint_step=0.03, max_points=4096, tolerance=1e-6
    ) -> Q4Sweep:
        """Map all eight branches and trace the current component both ways.

        max_points applies independently to each direction including the seed.
        """
        return sweep_q4(self, _joints(qpos), max_joint_step, max_points, tolerance)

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
        # Preserve the true seed for the constrained shoulder split. Clipping
        # J1 or J3 first would change the weighted optimum at a pole.
        rows = self._branches_q4(self._flange(target), q4, seed, configuration)
        seed = seed.copy()
        seed[3] = q4
        return self._select(rows, target, seed)

    def solve_configurations(self, target_pose, configurations, joint_seed):
        """Solve prescribed branches at one TCP. Invalid rows are zero, in input order.

        Returns a Boolean mask of length N and an (N, 7) joint array. Check
        the mask before using any row. Singular rows retain scalar seed handling.
        """
        target, seed = _pose(target_pose), _joints(joint_seed)
        configs = tuple(configurations)
        if not all(isinstance(c, Diana7Configuration) for c in configs):
            raise TypeError("Expected a sequence of Diana7Configuration objects")
        angles = np.array([c.redundancy for c in configs], dtype=float)
        signs = np.array([c.signs for c in configs], dtype=int).reshape(-1, 3)
        return self._solve_config_batch(
            target, self._flange(target), seed, angles, signs
        )

    def _configuration_rows(self, flange, seed, angles, signs):
        """Return geometric rows and their indices, setting aside singular cases."""
        lo, hi = self.lower_position_limits, self.upper_position_limits
        index = np.flatnonzero((lo[3] <= angles) & (angles <= hi[3]))
        if not len(index):
            return index, np.empty((0, 7)), index
        q4 = angles[index]
        rho2, arm, a, b, c, disc = self._wrist_quadratic(flange, q4)
        big = -b - np.copysign(np.sqrt(np.maximum(disc, 0)), b)
        # Use the complementary root via the product of roots near cancellation.
        small = np.divide(c, big, out=np.zeros_like(c), where=big != 0)
        root = np.where(
            signs[index, 1] > 0, np.maximum(big / a, small), np.minimum(big / a, small)
        )
        root = np.where(disc <= 0, -b / a, root)
        free = (abs(arm) < 1e-12) | (rho2 < 1e-24)
        fallback = index[free]
        cos5 = root / np.where(free, 1.0, arm)
        real = (disc >= -1e-14) & ~free & (abs(cos5) <= 1 + 1e-9)
        index = index[real]
        q5 = signs[index, 2] * np.arccos(np.clip(cos5[real], -1, 1))
        if not len(index):
            return index, np.empty((0, 7)), fallback
        q4 = angles[index]
        r5, q6, q7 = self._wrist_frame(flange, q4, q5, seed)
        owners, rows = self._shoulder_branches(
            r5, q4, q5, q6, q7, seed, shoulder=signs[index, 0]
        )
        return index[owners], rows, fallback

    def _solve_config_batch(self, target, flange, seed, angles, signs):
        index, rows, fallback = self._configuration_rows(flange, seed, angles, signs)
        result = np.zeros((len(angles), 7))
        ok = np.zeros(len(angles), dtype=bool)
        mapped, valid = self._map_limits(rows, seed, return_mask=True)
        index = index[valid]
        if len(index):
            # A prescribed physical angle is not free to change turns.
            mapped[:, 3] = angles[index]
            hit = self._matches(mapped, target)
            index, mapped = index[hit], mapped[hit]
            if np.any(index[1:] <= index[:-1]):
                # Multiple valid solutions per prescribed configuration.
                # Match scalar tie breaking and exclude fixed J4 from cost.
                delta = mapped - seed
                delta[:, 3] = 0
                cost = np.linalg.norm(delta * self.ik_nearst_weight, axis=1)
                order = np.argsort(cost, kind="stable")
                index, first = np.unique(index[order], return_index=True)
                mapped = mapped[order[first]]
            ok[index] = True
            result[index] = mapped
        for i in fallback:
            config = Diana7Configuration(*signs[i], angles[i])
            success, q = self.solve_configuration(target, config, seed)
            if success:
                ok[i] = True
                result[i] = q
        return ok, result

    def solve_q4(self, target_pose, q4, joint_seed):
        """Solve at fixed J4 using only a quadratic and angle recovery."""
        return self._fixed_arm(target_pose, joint_seed, 3, q4, self._branches_q4)

    def solve_q5(self, target_pose, q5, joint_seed):
        """Solve at fixed J5 using a quartic, without iteration or sampling."""
        return self._fixed_arm(target_pose, joint_seed, 4, q5, self._branches_q5)

    def solve_q6(self, target_pose, q6, joint_seed):
        """Solve at fixed J6 with a first-harmonic equation in J4."""
        return self._fixed_arm(target_pose, joint_seed, 5, q6, self._branches_q6)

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
        start[:3] = seed[:3]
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

    def _interval_ik(self, target, flange, seed):
        """Compare representatives of every retained branch, including contacts."""
        # Tighten only when a custom joint window or the pose tolerance
        # calls for it. The subdivision budget always remains bounded.
        lo, hi = self.lower_position_limits, self.upper_position_limits
        widths = hi - lo
        index = int(np.argmin(widths))
        narrowest = widths[index]
        # Near a fold in the J4 parameterization a narrow wrist
        # window can project to less than a floating-point spacing in J4.
        # Solve that window at its midpoint directly when it is very narrow.
        if narrowest <= 1e-5 and index in (3, 4, 5, 6):
            value = (lo[index] + hi[index]) / 2
            if index == 6:
                ok, q = self.solve_q7(target, value, seed, analytical=True)
            else:
                solve = (self.solve_q4, self.solve_q5, self.solve_q6)[index - 3]
                ok, q = solve(target, value, seed)
            if ok:
                return ok, q
        tolerance = max(
            1e-12, min(narrowest * 1e-3, self._pos_eps, self._rot_eps, 1e-8)
        )
        zones = feasible_intervals(self, target, BRANCHES, tolerance, 32768)
        angles = []
        signs = []
        for branch, region in zones.items():
            # Uncertain cells are candidates only. Verify against FK and
            # all limits exactly as for a regular configuration.
            points = set()
            for left, right in region.feasible + region.uncertain:
                points.update((left, right, (left + right) / 2))
                if left < seed[3] < right:
                    points.add(seed[3])
            angles.extend(sorted(points))
            signs.extend([branch] * len(points))
        if not angles:
            return False, None
        angles, signs = np.asarray(angles), np.asarray(signs)
        ok, rows = self._solve_config_batch(target, flange, seed, angles, signs)
        if ok.any():
            return self._nearest(rows[ok], seed)
        # Near a fold the spacing between representable J4 values can
        # exceed the entire feasible window. Use the local tangent once.
        _, raw, _ = self._configuration_rows(flange, seed, angles, signs)
        return self._project_limits(raw, target, seed)

    def _project_limits(self, rows, target, seed):
        """Project near misses to the most violated limit along the IK tangent."""
        lo, hi = self.lower_position_limits, self.upper_position_limits
        q = self._lift_angles(rows, seed)
        delta = np.clip(q, lo, hi) - q
        magnitude = np.max(abs(delta), axis=1)
        near = (magnitude > 0) & (magnitude < 0.05)
        if not near.any():
            return False, None
        q, delta = q[near], delta[near]
        # To first order J v = 0 preserves the TCP. The largest violation
        # gives one scalar equation v[j] * step = delta[j]. Only FK and
        # the actual joint bounds decide whether to accept the result.
        v = np.linalg.svd(self.get_jacobian(q))[2][:, -1]
        i, j = np.arange(len(q)), np.argmax(abs(delta), axis=1)
        valid = abs(v[i, j]) > 1.0e-12
        step = delta[i[valid], j[valid]] / v[i[valid], j[valid]]
        trial = np.clip(q[valid] + v[valid] * step[:, None], lo, hi)
        return self._nearest(trial[self._matches(trial, target)], seed)

    def get_nearest_ik(
        self,
        target_pose,
        joint_seed,
        *,
        cost_tolerance=1.0e-4,
        max_cells=32768,
        angle_tolerance=1.0e-14,
    ) -> NearestIK:
        """Minimize weighted distance to a seed over the eight J4 branches.

        max_cells limits the refinement after finding an initial candidate. The
        gap is a double-precision estimate, without directed rounding.
        """
        return nearest_ik(
            self,
            _pose(target_pose),
            _joints(joint_seed),
            cost_tolerance,
            max_cells,
            angle_tolerance,
        )

    def get_ik(
        self, target_pose, joint_seed, num_samples=None, search_mode="continuous"
    ):
        """Return (success, q) or (False, None) for a world TCP target."""
        target, seed = _pose(target_pose), _joints(joint_seed)
        n = self._samples if num_samples is None else num_samples
        self._check_count(n)
        self._check_mode(search_mode)
        if search_mode == "nearest":
            result = self.get_nearest_ik(target, seed)
            return result.joints is not None, result.joints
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
        if search_mode in ("closed_form", "interval"):
            # Clip only the fixed parameters, preserving the true shoulder costs.
            start[0, :3] = seed[:3]
            candidates = np.vstack(
                (
                    self._seed_quartics(flange, start[0]),
                    self._branches_q6(flange, start[0, 5], start[0]),
                    self._branches_q4(flange, start[0, 3], start[0]),
                )
            )
            fixed_ok, fixed = self._select(candidates, target, seed)
            if search_mode == "closed_form":
                return fixed_ok, fixed
            # Include seed wrist angles in interval search to avoid large
            # changes in J5..7 where the J4 parameterization folds.
            ok, varied = self._interval_ik(target, flange, seed)
            if not ok:
                return fixed_ok, fixed
            if not fixed_ok:
                return True, varied
            return self._nearest(np.stack((fixed, varied)), seed)
        analytical = search_mode == "analytical"
        grid = np.linspace(lo[6], hi[6], n)
        samples = np.append(grid, start[0, 6])
        ok, q = self._solve_samples(flange, target, seed, samples, analytical)
        if not ok and hi[6] > lo[6]:
            return self._solve_samples(
                flange, target, seed, (grid[:-1] + grid[1:]) / 2, analytical
            )
        return ok, q
