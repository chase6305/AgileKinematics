# AgileKinematics

English | [中文](README_CN.md)

NumPy kinematics for the seven-axis Agile Diana 7. Analytical FK, closed-form IK at fixed J4, J5, J6 or J7 and hybrid IK use the bundled [Diana 7 URDF](Agile/Diana_7/Diana_7.urdf).

| Fixed TCP · J7 sweep | TCP circle · 200 mm radius |
|:---:|:---:|
| ![Fixed TCP · J7 sweep](docs/swivel.gif) | ![TCP circle · 200 mm radius](docs/circle.gif) |

**Run the [circle demo](examples/viser_demo.py) shown on the right.** From the repository root, run the commands below, then open [Viser](http://127.0.0.1:8081) and select **Play**.

```bash
python -m pip install -e '.[visualization]'
python examples/viser_demo.py --demo trajectory --nearest
```

## Features

- Single and batched forward kinematics, individual link frames, base and tool transforms.
- Seven-axis limits across all eight branches and fixed-TCP paths with continuous joint winding.
- Fixed-J4, fixed-J5, fixed-J6 and fixed-J7 inverse kinematics, continuous tracking and global sampling.
- Weighted nearest IK with physical turn limits, a cost gap estimate and FK verification.
- TCP waypoint tracking with joint step limits and optional loop closure.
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

Given J4, J5, J6 or J7, solve for the remaining six joints without a grid or iterative IK. This example uses the original joint angles to check a round trip.

```python
pose = solver.get_fk(q)
ok4, fixed4 = solver.solve_q4(pose, q[3], seed)
ok5, fixed5 = solver.solve_q5(pose, q[4], seed)
ok6, fixed6 = solver.solve_q6(pose, q[5], seed)
ok7, fixed7 = solver.solve_q7(pose, q[6], seed, analytical=True)
ok, tracked = solver.get_ik(pose, q + 0.001, search_mode="closed_form")
```

- For tracking, pass the previous solution as the seed to `closed_form`. It separately holds J4, J5, J6 or J7 at the clipped seed value and selects the weighted nearest candidate passing limits and FK verification. It returns `(False, None)` when those branches fail, even if other redundant angles are feasible. It never falls back to sampling or iteration. Use `analytical` for broader coverage when far from the seed.
- All three URDFs use double-precision values for π and ±π/2 in joint origins. The default `geometry="urdf"` reads them directly. The optional `geometry="nominal"` rounds the rotation matrix entries to remove trigonometric roundoff. Both use identical translations and limits.
- By default, `solve_q7` allows numerical correction and iterative fallback. Pass `analytical=True` for closed-form IK with FK verification only.
- `search_mode="analytical"` samples J7 as in global mode and solves each sample in closed form. It does not optimize the continuous redundant coordinate. Repeated roots and degenerate poses can cause missed candidates.

### Two elbow solutions at fixed J6

![Two elbow solutions at fixed J6](docs/j6.gif)

Both arms keep the flange facing down at the same TCP position (945, 0, 500) mm. J6 sweeps from −113.5° to −108.3° and back. At each frame, the two seeds select distinct J4 roots for the same J6 angle.

Both branches satisfy the **default and safe limits** on all seven joints across all 96 frames. J4 ranges from **6.43° to 8.67°** on the left and **18.53° to 20.81°** on the right. Both plots use the same scale with a 0° baseline.

[Reproduce the motion and check joint margins](examples/fixed_j6.py) with `python examples/fixed_j6.py`.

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

Query all eight branches together. Each has its own `max_cells` budget. Use `config.signs` to identify the current branch. For several configurations at one target, `solve_configurations` returns a Boolean mask and an `(N, 7)` array in input order. Filter with the mask before using the rows. Invalid rows contain zeros.

```python
from diana_7_solver import Diana7Configuration

zones = solver.get_all_feasible_q4_intervals(target)
configs = [Diana7Configuration(*key, q[3]) for key in zones]
valid, rows = solver.solve_configurations(target, configs, q)
print(zones[config.signs], rows[valid])

path = solver.trace_q4(q, q[3] + 0.01, max_joint_step=0.03)
print(path.reached, path.reason, path.joints[-1])

sweep = solver.get_q4_sweep(q, max_joint_step=0.03)
print(sweep.joints[[0, sweep.index, -1], 3])
print(sweep.lower_reason, sweep.upper_reason)
```

**Two valid endpoints can be disconnected.** The [fixed-TCP example](examples/feasible_motion.py) starts at J4 = 0.798542 rad. It reaches 0.70 rad on the same branch. A gap prevents travel to 0.59 rad, so the path stops near 0.613427 rad.

`trace_q4` starts at the input joints and changes J4 monotonically on one branch. It bounds each joint step and tracks the physical winding along the path. Check `path.reached` before using the final sample. A partial path can report `boundary` (end of the feasible component), `winding` (current turn reaches a limit), `uncertain`, `budget` (point cap) or `verification` (FK or step check failed). These are geometric samples without time parameterization or collision checks.

`get_q4_sweep` shares one eight-branch interval query between both directions. Rows of `joints` are ordered by increasing J4, with the starting pose at `joints[index]`. Each direction gets its own `max_points` allowance including the start. See `sweep.intervals[sweep.signs]` for every component of this branch.

## Nearest IK under all seven limits

To discourage J1 motion, give it a weight of 2. The objective `||(q - seed) * weight||₂` uses physical joint angles and distinguishes different turns. Individual weights may be zero.

```python
solver.set_ik_nearst_weight([2, 1, 1, 1, 1, 1, 1])
result = solver.get_nearest_ik(target, seed, cost_tolerance=1e-4)
print(result.reason, result.cells)
if result.joints is not None:
    print(result.joints, result.cost, result.gap)
```

`cost` measures the best candidate verified by joint limits and FK. The estimated remaining improvement is `gap = cost - lower_bound`, in radians with unit weights. Only `reason == "tolerance"` sets `converged`. The other outcomes are `budget` (subdivision budget reached), `resolution` (angle resolution reached) and `empty` (no candidate or remaining interval). With no candidate, `joints` is `None`.

The default `max_cells=32768` counts refinement cells after the initial candidate search. The minimum cell width is controlled by `angle_tolerance=1e-14`. Fixed-parameter IK uses closed-form formulas. Finding the nearest solution uses numerical branch and bound. The double-precision cost gap is an estimate without a rigorous global optimality guarantee. See the [derivation in Chinese](docs/closed_form.md).

## Tracking a TCP loop back to the initial joints

On a redundant arm the same TCP pose can have different joint angles after a round trip. This example traces a circle of radius 20 mm in the world XY plane with fixed orientation and requires the original seven joint angles at the end.

```python
phase = np.linspace(0, 2 * np.pi, 97)[1:]
targets = np.repeat(target[None], len(phase), axis=0)
targets[:, :2, 3] += 0.02 * np.column_stack((np.cos(phase) - 1, np.sin(phase)))
loop = solver.trace_tcp(q, targets, close_loop=True, search_mode="nearest")
print(loop.reason, len(loop.joints) - 1)
if loop.reached:
    np.testing.assert_array_equal(loop.joints[-1], q)
```

`trace_tcp` takes the next N targets as an `(N, 4, 4)` array. The first output row is the input posture, followed by one row per successful target. The default mode is `continuous` with the previous solution as seed. With `close_loop=True`, the final target must match the starting TCP. The seed shifts toward the starting joints according to the number of remaining samples. Use uniformly timed samples for a uniform return schedule.

An IK failure (`ik`) or a joint step exceeding `max_joint_step` (`step`, default 0.1 rad) stops the path at the verified prefix. The final step must pass the same check. Only the given waypoints are checked. Interpolation and collision checks are outside this method. Use `trace_q4` for motion on one branch at a fixed TCP.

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
| `solve_q6(target_pose, q6, joint_seed)` | First-harmonic equation in J4 at fixed J6. |
| `solve_q7(target_pose, q7, joint_seed)` | Same result convention with a prescribed physical J7 angle. |

- The default `continuous` mode tries damped least squares from the seed before global sampling. Use the previous solution as the next seed.
- `nearest` returns the best verified candidate. Success indicates feasibility. Use `get_nearest_ik` to inspect convergence.
- `interval` handles tight limits or a locked joint. It compares four seed-based solutions with representatives of the eight branches, tries a single Jacobian null-space projection for near misses, then verifies limits and FK. Subdivision and projection are numerical. The search can miss isolated solutions and does not guarantee a global minimum.
- `global` samples 73 J7 angles by default and includes the clipped seed angle. A failed search also tries interval midpoints. The solver ranks feasible candidates by the weighted Euclidean distance to the seed. Use `set_ik_nearst_weight(weight)` to set weights. Sampling can miss narrow intervals and singular solutions.
- `Diana7Solver(limit_mode="safe")` and `"soft"` select alternate URDFs. Use `get_position_limits()` and `set_position_limits(lower, upper)` to inspect or override bounds. IK enforces joint limits. FK evaluates the supplied angles directly. Collision, speed and path safety checks are outside the solver.

## Viser simulation

Install `.[visualization]`, run `agile-viser-lab` and open the [local page](http://127.0.0.1:8081). Alternatively, run one of these from the repository root.

```bash
python examples/viser_demo.py --demo interactive --port 8081
python examples/viser_demo.py --demo j7 --analytical --port 8082
python examples/viser_demo.py --demo trajectory --closed-form --port 8083
python examples/viser_demo.py --demo intervals --port 8084
python examples/viser_demo.py --demo j6 --port 8085
python examples/viser_demo.py --demo trajectory --nearest --port 8086
```

![Diana 7 controls](docs/viser.png)

Select an **Experiment** or use **Reset pose** to return home. Joint angles are in degrees and TCP coordinates in millimetres.

| Argument | Mode | Interaction |
|:--|:--|:--|
| `interactive` | FK / IK | Move the joint sliders or drag the TCP arrows and rotation rings. |
| `j4` | Fixed TCP · J4 | Move J4 to explore the quadratic solution. |
| `j5` | Fixed TCP · J5 | Move J5 while holding the TCP pose. |
| `j6` | Fixed TCP · J6 | Move J6 and recover J4 from a first harmonic. |
| `j7` | Fixed TCP · J7 | Change J7 and observe the other six joints compensate to hold the TCP. |
| `intervals` | Seven limits · J4 | Teal marks feasible ranges and amber marks unresolved cells. The arrow identifies the current branch. Use Play or select a Path index. |
| `trajectory` | TCP circle | Starts with the wrist pointing away from the base. Press Play to trace a 400 mm diameter circle in world XY with the flange facing down. |

Fixed-joint experiments enable **Hold jumps > 30°** by default. A slider change that moves any joint by more than 30° holds the last pose. Turn the guard off to explore distant branches. Resetting the J5 and J6 demos sets J5 to −1.2 rad to allow travel in both directions.

Switching to `intervals` keeps the current pose. **Reset pose** loads the disconnected example. The circle demo biases the seed toward the initial posture over the remaining arc and pauses on joint jumps above 0.1 rad per frame. This threshold applies only to the display.

`--nearest` uses weighted IK for TCP dragging and the circle demo. The panel shows the cost, estimated gap, cell count and stop reason. The interactive budget is 4,096 cells. Consecutive drag events retain the latest target and playback follows its own clock.

Use `--interval` for interval IK during TCP dragging and circle playback. Use `--limits safe` or `--limits soft` to change limits. The panel reports the actual TCP and residuals. A failed solve pauses playback and holds the last valid pose.

## Tests

```bash
python -m pytest -q
python examples/feasible_motion.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python tools/benchmark_ik.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python tools/benchmark_intervals.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python tools/benchmark_nearest.py --count 270 --cost-tolerance 1e-5
```

`benchmark_nearest.py` compares `global`, `interval` and `nearest` with identical targets, seeds and weights. Mean costs include only targets solved by all three methods. Use `--limits soft` for multi-turn limits or vary `--max-cells` to see how the budget affects the estimated gap.

Tests cover independent SciPy transforms, finite differences, null-space motion, IK round trips and limits. Installing Viser enables interaction and trajectory tests.

## Algorithm and references

The elbow and wrist offsets prevent direct use of the spherical wrist decomposition in the reference project `7DofSRSKinematics`. Fixing J7 determines Link6. The squared shoulder-to-Joint6 distance and its axial projection eliminate J5 and yield a quartic in tan(J4/2). Real roots give J5, J6 and two shoulder decompositions. Ferrari factorization uses a closed-form cubic resolvent and two quadratics. At J2 = 0 the solver splits the observable sum of J1 and J3 using weights and joint limits. FK checks each returned pose within 1e-8 m and 1e-8 rad by default.

At fixed J4, let $(U,V)$ be the transverse shoulder-to-flange coordinates rotated by J7, and $A$ the pre-J5 axial X component of the shoulder-to-J5 vector. With $X=A\cos q_5$, the distance constraint gives $U=C-kX$ where $k=-0.0122/0.087$. Combining $V^2=A^2-X^2$ with the known transverse radius yields a quadratic in $X$. At fixed J5, both $U$ and $V$ are linear in $1,\cos q_4,\sin q_4$, giving a quartic by half-angle substitution.

At fixed J6, eliminating the wrist variables yields $a+b\cos q_4+d\sin q_4=0$. See the [derivation and singular cases (Chinese)](docs/closed_form.md).

See the [robot assets](Agile/Diana_7/) and [solver implementation](src/diana_7_solver.py).

[Shoulder closure derivation and two-stage experiment for the previous URDF (Chinese)](docs/shoulder_closure.md)
