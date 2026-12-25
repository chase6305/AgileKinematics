# AgileKinematics

[中文](README.md) | English

NumPy kinematics for the seven-axis Agile Diana 7. Analytical FK, closed-form IK at fixed J4, J5 or J7 and hybrid IK use the bundled [Diana 7 URDF](Agile/Diana_7/Diana_7.urdf).

| Fixed TCP · J7 sweep | TCP circle · 55 mm radius |
|:---:|:---:|
| ![Fixed TCP · J7 sweep](docs/swivel.gif) | ![TCP circle · 55 mm radius](docs/circle.gif) |

## Features

- Single and batched forward kinematics, individual link frames, base and tool transforms.
- Fixed-J4, fixed-J5 and fixed-J7 inverse kinematics, continuous tracking and global sampling.
- Periodic joint limits, weighted solution selection and FK verification.
- Analytical geometric Jacobian and null-space projection.
- Interactive Viser experiments with the supplied GLB meshes.

## Installation

Requires Python 3.10 or later. The second command includes testing and visualization dependencies.

```bash
python -m pip install -e .
python -m pip install -e '.[test,visualization]'
```

## Quick start

```python
import numpy as np
from diana_7_solver import Diana7Solver

solver = Diana7Solver()
q = np.array([0.3, -0.5, 0.7, 1.0, -0.4, 0.8, -0.2])
target = solver.get_fk(q)
seed = np.zeros(7)
ok, joints = solver.get_ik(target, seed)
if ok:
    print(joints)
    print(solver.get_fk(joints))
    print(solver.get_jacobian(joints))

# Fix J7 and solve for the other six joints.
ok, fixed = solver.solve_q7(target, q[6], seed)
```

To compare solutions across J7 samples, run

```python
ok, joints = solver.get_ik(target, seed, num_samples=73, search_mode="global")
```

## Closed-form IK without sampling

Given J4, J5 or J7, solve for the remaining six joints without a grid or iterative IK. This example uses the original joint angles to check a round trip.

```python
pose = solver.get_fk(q)
ok4, fixed4 = solver.solve_q4(pose, q[3], seed)
ok5, fixed5 = solver.solve_q5(pose, q[4], seed)
ok7, fixed7 = solver.solve_q7(pose, q[6], seed, analytical=True)
ok, tracked = solver.get_ik(pose, q + 0.001, search_mode="closed_form")
```

- For tracking, pass the previous solution as the seed to `closed_form`. It separately holds J4, J5 or J7 at the clipped seed value and selects the weighted nearest candidate passing limits and FK verification. It returns `(False, None)` when those branches fail, even if other redundant angles are feasible. It never falls back to sampling or iteration. Use `analytical` for broader coverage when far from the seed.
- All three URDFs use double-precision values for π and ±π/2 in joint origins. The default `geometry="urdf"` reads them directly. The optional `geometry="nominal"` rounds the rotation matrix entries to remove trigonometric roundoff. Both use identical translations and limits.
- By default, `solve_q7` allows numerical correction and iterative fallback. Pass `analytical=True` for closed-form IK with FK verification only.
- `search_mode="analytical"` samples J7 as in global mode and solves each sample in closed form. It does not optimize the continuous redundant coordinate. Repeated roots and degenerate poses can cause missed candidates.

## Single-parameter configuration IK

Diana 7 uses the physical J4 angle as the continuous coordinate. The shoulder, quadratic root and wrist signs give up to eight distinct configurations. J4 differs from the elbow-plane swivel in the SRS reference. A prescribed configuration requires no sampling or iterative IK.

```python
config = solver.get_configuration(q)
ok, recovered = solver.solve_configuration(target, config, seed)
intervals = solver.get_q4_intervals(target)
```

`get_q4_intervals` applies geometry and J4 limits only. `solve_configuration` checks the other six joints. See the [derivation and singular cases (Chinese)](docs/closed_form.md) and run `python examples/closed_form_branches.py` to verify eight solutions for one target.

### J4 intervals under all seven joint limits

![Eight branches at a fixed TCP](docs/limits.gif)

Bars show feasible intervals for each branch. Green marks the active branch and orange shows the current J4. Only the three configuration signs are used when finding intervals.

```python
ranges = solver.get_feasible_q4_intervals(target, config, tolerance=1e-6)
print(ranges.feasible, ranges.uncertain)
```

The solver bounds the variation of each joint over geometric intervals and subdivides ambiguous cells. `feasible` gives numerical inner intervals. `uncertain` retains unresolved boundaries, singularities and cells exceeding the work budget, including possible isolated solutions. `tolerance` limits individual subdivision widths. Merged uncertain ranges can be wider. Pointwise periodic feasibility does not ensure continuous winding, speed compliance or collision avoidance.

## API and numerical conventions

Joint1 through Joint7 use radians. Distances use metres. Transforms act on column vectors. Set `solver.world_to_base` to the world pose of the base and use `solver.set_tcp(T)` for the tool pose in ee_link. Both default to identity.

| Method | Result |
|:--|:--|
| `get_fk(q, index=-1)` | World TCP pose or Link1 through Link7 for indices 0 through 6. Accepts (7,) or (N, 7). |
| `get_all_fk_mat(q)` | Seven link poses followed by the TCP. Returns a list or an (N, 8, 4, 4) array. |
| `get_jacobian(q)` | World-frame 6 × 7 Jacobian, linear velocity first. Supports batches. |
| `get_null_space_velocity(q, v)` | Preferred velocity projected into the instantaneous Jacobian null space. |
| `get_null_space_direction(q)` | One unit null vector from SVD. Its sign can change. |
| `get_ik(target_pose, joint_seed)` | Returns `(True, joints)` on success and `(False, None)` on failure. |
| `solve_q4(target_pose, q4, joint_seed)` | Quadratic solution at fixed J4. |
| `solve_q5(target_pose, q5, joint_seed)` | Quartic solution at fixed J5. |
| `solve_q7(target_pose, q7, joint_seed)` | Same result convention with a prescribed physical J7 angle. |

- The default `continuous` mode tries damped least squares from the seed before global sampling. Use the previous solution as the next seed.
- `global` samples 73 J7 angles by default and includes the clipped seed angle. A failed search also tries interval midpoints. The solver ranks feasible candidates by the weighted Euclidean distance to the seed. Use `set_ik_nearst_weight(weight)` to set weights. Sampling can miss narrow intervals and singular solutions.
- `Diana7Solver(limit_mode="safe")` and `"soft"` select alternate URDFs. Use `get_position_limits()` and `set_position_limits(lower, upper)` to inspect or override bounds. IK enforces joint limits. FK evaluates the supplied angles directly. Collision, speed and path safety checks are outside the solver.

## Viser simulation

Install `.[visualization]`, run `agile-viser-lab` and open the [local page](http://127.0.0.1:8081). Alternatively, run one of these from the repository root.

```bash
python examples/viser_demo.py --demo interactive --port 8081
python examples/viser_demo.py --demo j7 --analytical --port 8082
python examples/viser_demo.py --demo trajectory --closed-form --port 8083
```

![Diana 7 controls](docs/viser.png)

Select an **Experiment** or use **Reset pose** to return home. Joint angles are in degrees and TCP coordinates in millimetres.

| Argument | Mode | Interaction |
|:--|:--|:--|
| `interactive` | FK / IK | Move the joint sliders or drag the TCP arrows and rotation rings. |
| `j4` | Fixed TCP · J4 | Move J4 to explore the quadratic solution. |
| `j5` | Fixed TCP · J5 | Move J5 while holding the TCP pose. |
| `j7` | Fixed TCP · J7 | Change J7 and observe the other six joints compensate to hold the TCP. |
| `trajectory` | TCP circle | Press Play to follow a 55 mm radius circle in world XY at constant orientation. |

Use `--limits safe` or `--limits soft` to change limits. The panel reports the actual TCP and residuals. A failed solve pauses playback and holds the last valid pose.

## Tests

```bash
python -m pytest -q
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python tools/benchmark_ik.py
```

Tests cover independent SciPy transforms, finite differences, null-space motion, IK round trips and limits. Installing Viser enables interaction and trajectory tests.

## Algorithm and references

The elbow and wrist offsets prevent direct use of the spherical wrist decomposition in the reference project `7DofSRSKinematics`. Fixing J7 determines Link6. The squared shoulder-to-Joint6 distance and its axial projection eliminate J5 and yield a quartic in tan(J4/2). Real roots give J5, J6 and two shoulder decompositions. Ferrari factorization uses a closed-form cubic resolvent and two quadratics. At J2 = 0 the solver splits the observable sum of J1 and J3 using weights and joint limits. FK checks each returned pose within 1e-8 m and 1e-8 rad by default.

At fixed J4, let $(U,V)$ be the transverse shoulder-to-flange coordinates rotated by J7, and $A$ the pre-J5 axial X component of the shoulder-to-J5 vector. With $X=A\cos q_5$, the distance constraint gives $U=C-kX$ where $k=-0.0122/0.087$. Combining $V^2=A^2-X^2$ with the known transverse radius yields a quadratic in $X$. At fixed J5, both $U$ and $V$ are linear in $1,\cos q_4,\sin q_4$, giving a quartic by half-angle substitution.

See the [robot assets](Agile/Diana_7/) and [solver implementation](src/diana_7_solver.py).

[Shoulder closure derivation and two-stage experiment for the previous URDF (Chinese)](docs/shoulder_closure.md)
