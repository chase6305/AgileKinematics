"""Viser playground for the Diana 7. All scene edits run on the simulation thread."""

import argparse
import inspect
import time
from collections import deque
from pathlib import Path
from queue import Empty
from threading import Condition

import numpy as np
from viser import ViserServer
from viser.transforms import SO3

from diana_7_solver import Diana7Solver

HOME = np.array([0.3, -0.3, 0.2, 1.8, -0.4, 1.0, -0.2])
# The flange face points along -Z of Link7. With J3 = J5 = 0 and
# J6 = J2 + J4 - pi, the wrist extends outwards and the face points down.
CIRCLE_HOME = np.deg2rad([0, 42, 0, 81, 0, -57, 0])
CIRCLE_RADIUS = 0.2
INTERVAL_HOME = np.array(
    [2.279357, 1.116216, 1.943361, 0.798542, -2.641776, 2.789643, 0.711002]
)
MODES = {
    "interactive": "FK / IK",
    "j4": "Fixed TCP · J4",
    "j5": "Fixed TCP · J5",
    "j6": "Fixed TCP · J6",
    "j7": "Fixed TCP · J7",
    "intervals": "Seven limits · J4",
    "trajectory": "TCP circle",
}


FIXED_JOINTS = {MODES[f"j{i}"]: i - 1 for i in (4, 5, 6, 7)}


def circle(phase):
    return CIRCLE_RADIUS * np.array([np.cos(phase) - 1, np.sin(phase), 0.0])


def set_pose(handle, t):
    handle.position = t[:3, 3]
    handle.wxyz = SO3.from_matrix(t[:3, :3]).wxyz


def interval_chart(zones, active, travel):
    """Static chart in degrees. Scale to the visible J4 domain."""
    spans = [span for z in zones.values() for span in z.feasible + z.uncertain]
    if not spans:
        return "No intervals found"
    left = min(a for a, _ in spans)
    right = max(b for _, b in spans)
    scale = 100 / max(right - left, 1e-12)

    def band(span, color):
        a, b = span
        return (
            f'<i style="position:absolute;left:{(a - left) * scale:.5f}%;'
            f'width:{(b - a) * scale:.5f}%;min-width:1px;height:100%;background:{color}"></i>'
        )

    rows = []
    for signs, z in zones.items():
        label = "".join("+" if sign > 0 else "−" for sign in signs)
        bars = "".join(band(span, "#008c80") for span in z.feasible)
        bars += "".join(band(span, "#edaa35") for span in z.uncertain)
        rows.append(
            f'<div style="display:flex;align-items:center;gap:6px">{"▶" if signs == active else "·"} {label}'
            f'<div style="position:relative;flex:1;height:7px;background:#8883">{bars}</div></div>'
        )
    return (
        '<div style="padding:0 10px;font:12px/1.4 monospace">'
        f"J4 {np.degrees(left):.2f}° … {np.degrees(right):.2f}°"
        + "".join(rows)
        + '<span style="color:#008c80">■ feasible</span> '
        + '<span style="color:#edaa35">■ unresolved</span><br>'
        + f"Playback {np.degrees(travel[0, 3]):.2f}° … {np.degrees(travel[-1, 3]):.2f}°</div>"
    )


class _Events:
    """Replace stale drag targets without reordering mode or reset events."""

    def __init__(self):
        self.pending = deque()
        self.ready = Condition()

    def put(self, item):
        with self.ready:
            if (
                item[0] in ("drag", "scrub")
                and self.pending
                and self.pending[-1][0] == item[0]
            ):
                self.pending[-1] = item
            else:
                self.pending.append(item)
            self.ready.notify()

    def get(self, timeout):
        with self.ready:
            if not self.ready.wait_for(lambda: bool(self.pending), timeout):
                raise Empty
            return self.pending.popleft()


class Lab:
    def __init__(
        self,
        server,
        solver,
        demo,
        analytical=False,
        *,
        closed_form=False,
        interval=False,
        nearest=False,
    ):
        self.analytical = analytical or closed_form or interval or nearest
        if nearest:
            self.search_mode = "nearest"
        elif interval:
            self.search_mode = "interval"
        elif closed_form:
            self.search_mode = "closed_form"
        else:
            self.search_mode = "analytical" if analytical else "continuous"
        self.server, self.solver = server, solver
        self.events = _Events()
        scene, gui = server.scene, server.gui
        gui.configure_theme(
            show_logo=False, show_share_button=False, brand_color=(0, 125, 119)
        )
        scene.add_grid("/floor", width=3, height=3, cell_size=0.1, section_size=0.5)
        scene.add_frame("/base", axes_length=0.17, axes_radius=0.003)
        meshes = Path(solver.urdf_path).parent / "Visual/glb"
        scene.add_glb("/BaseLink", (meshes / "BaseLink.glb").read_bytes())
        self.links = [
            scene.add_glb(f"/Link{i}", (meshes / f"Link{i}.glb").read_bytes())
            for i in range(1, 8)
        ]
        self.tcp = scene.add_frame("/TCP", axes_length=0.105, axes_radius=0.004)
        self.control = scene.add_transform_controls(
            "/target", scale=0.18, depth_test=False
        )
        # Viser 1.0 uses pixels. Viser 1.1 defaults to world units (metres).
        spline = scene.add_spline_catmull_rom
        width = (
            {"thickness": 0.004}
            if "thickness" in inspect.signature(spline).parameters
            else {"line_width": 2.0}
        )
        self.path = spline(
            "/circle",
            np.stack(
                [circle(t) for t in np.linspace(0, 2 * np.pi, 64, endpoint=False)]
            ),
            closed=True,
            color=(0, 160, 145),
            **width,
        )
        gui.add_markdown(f"## Diana 7\n{solver.geometry} · {self.search_mode}")
        self.mode = gui.add_dropdown(
            "Experiment", tuple(MODES.values()), initial_value=MODES[demo]
        )
        self.hint = gui.add_markdown("")
        self.chart = gui.add_html("", visible=False)
        self.scrub = gui.add_slider("Path index", 0, 1, 1, 0, visible=False)
        self.scrub.on_update(lambda e: self.enqueue(e, "scrub"))
        self.hold_jumps = gui.add_checkbox("Hold jumps > 30°", True, visible=False)
        self.play = gui.add_checkbox("Play", False)
        self.reset = gui.add_button("Reset pose")
        self.metrics = gui.add_markdown("")
        self.sliders = []
        with gui.add_folder("Joint angles · degrees"):
            for i, (lo, hi) in enumerate(
                zip(
                    solver.lower_position_limits,
                    solver.upper_position_limits,
                    strict=True,
                )
            ):
                slider = gui.add_slider(
                    f"J{i + 1}",
                    float(np.degrees(lo)),
                    float(np.degrees(hi)),
                    0.1,
                    float(np.degrees(HOME[i])),
                )
                self.sliders.append(slider)
                slider.on_update(lambda e, i=i: self.enqueue(e, i))
        self.mode.on_update(lambda e: self.enqueue(e, "mode"))
        self.reset.on_click(lambda e: self.events.put(("reset", None)))
        self.control.on_update(self.drag)
        server.on_client_connect(self.camera)
        self.update("reset", None)

    def prepare_travel(self):
        sweep = self.solver.get_q4_sweep(self.q)
        self.travel = sweep.joints
        self.index = sweep.index
        self.direction = 1
        self.chart.content = interval_chart(sweep.intervals, sweep.signs, self.travel)
        self.scrub.max = max(1, len(self.travel) - 1)
        self.scrub.disabled = self.play.disabled = len(self.travel) < 2
        self.hint.content = (
            "Play the connected path at fixed TCP. Signs are shoulder / root / wrist."
            f"  \nStops · {sweep.lower_reason} / {sweep.upper_reason}"
        )

    def camera(self, client):
        if self.mode.value == MODES["trajectory"]:
            client.camera.position = (1.30, -1.19, 1.18)
            client.camera.look_at = (0.72, 0.13, 0.36)
            client.camera.fov = np.deg2rad(44)
            client.camera.up_direction = (0, 0, 1)
            return
        if self.mode.value == MODES["intervals"]:
            client.camera.position = (0.38, -1.33, 0.98)
            client.camera.look_at = (-0.15, -0.29, 0.39)
            client.camera.up_direction = (0, 0, 1)
            return
        client.camera.position = (0.56, 1.00, 0.91)
        client.camera.look_at = (-0.11, -0.08, 0.55)
        client.camera.up_direction = (0, 0, 1)

    def enqueue(self, event, key):
        if event.client is not None:
            self.events.put((key, event.target.value))

    def drag(self, event):
        t = np.eye(4)
        t[:3, 3] = event.target.position
        t[:3, :3] = SO3(event.target.wxyz).as_matrix()
        self.events.put(("drag", t))

    def _solve_target(self, seed):
        if self.search_mode == "nearest":
            result = self.solver.get_nearest_ik(self.target, seed, max_cells=4096)
            self.cost_report = f"  \nSearch · {result.reason} · {result.cells} cells"
            if result.joints is not None:
                self.cost_report += f"  \nCost {result.cost:.5g} · gap {result.gap:.2g}"
            return result.joints is not None, result.joints
        return self.solver.get_ik(self.target, seed, search_mode=self.search_mode)

    def update(self, key, value):
        mode = self.mode.value
        joint = FIXED_JOINTS.get(mode)
        fixed = joint is not None
        moving = mode == MODES["trajectory"]
        intervals = mode == MODES["intervals"]
        ok = True
        failure = "No solution"
        self.cost_report = ""
        if key in ("reset", "mode"):
            if moving:
                self.q = CIRCLE_HOME.copy()
                if key == "mode":
                    for client in self.server.get_clients().values():
                        self.camera(client)
            elif key == "reset":
                self.q = (INTERVAL_HOME if intervals else HOME).copy()
                if joint in (4, 5):
                    # The generic home lies at a J5 fold. Start the wrist
                    # demos where both slider directions have room to move.
                    self.q[4] = -1.2
            self.target = self.solver.get_fk(self.q)
            self.anchor = self.target.copy()
            self.phase = 0.0
            self.cycle_start = self.q.copy()
            self.play.value = False
            self.hold_jumps.visible = fixed
            self.play.visible = moving or intervals
            self.play.disabled = False
            self.scrub.visible = self.chart.visible = intervals
            self.path.visible = moving
            self.path.position = self.anchor[:3, 3]
            self.control.visible = not (fixed or moving or intervals)
            self.hint.content = (
                f"Flange down · XY circle · radius {CIRCLE_RADIUS * 1000:.0f} mm"
                if moving
                else f"Move J{joint + 1} while keeping the TCP pose fixed."
                if fixed
                else "Drag the TCP arrows and rings or move a joint slider."
            )
            if intervals:
                self.prepare_travel()
            for i, slider in enumerate(self.sliders):
                slider.disabled = intervals or moving or (fixed and i != joint)
        elif intervals:
            if key == "scrub":
                self.play.value = False
                self.index = min(max(0, int(value)), len(self.travel) - 1)
            elif key == "tick" and len(self.travel) > 1:
                if not 0 <= self.index + self.direction < len(self.travel):
                    self.direction *= -1
                self.index += self.direction
            else:
                return
            q = self.travel[self.index]
        elif key == "tick" and moving:
            delta = value * np.pi / 4
            phase = self.phase + delta
            self.target[:3, 3] = self.anchor[:3, 3] + circle(phase)
            # A closed TCP curve can accumulate null-space drift. Distribute
            # the return to the initial posture over the remaining arc.
            turn = 2 * np.pi
            remaining = turn - (np.sign(delta) * self.phase) % turn
            if remaining < 1.0e-12:
                remaining = turn
            blend = min(1.0, abs(delta) / remaining)
            seed = self.q + blend * (self.cycle_start - self.q)
            if self.search_mode == "analytical":
                # Include the radial wrist angle in the J7 samples. Otherwise
                # the coarse grid can jump branches near the J5 = 0 fold.
                seed[6] = np.arctan2(-self.target[1, 3], self.target[0, 3])
            ok, q = self._solve_target(seed)
            if ok and np.max(abs(q - self.q)) > 0.1:
                # Hold the last pose on a visible branch jump, even at a
                # loop boundary. This is a display guard, not a speed limit.
                ok = False
                failure = "Joint step exceeds 0.1 rad"
            if ok:
                self.phase = phase % turn
        elif key == "drag" and not fixed and not moving:
            self.target = value
            ok, q = self._solve_target(self.q)
        elif isinstance(key, int) and not moving:
            angle = np.clip(
                np.radians(value),
                self.solver.lower_position_limits[key],
                self.solver.upper_position_limits[key],
            )
            if fixed:
                if key != joint:
                    return
                if key == 6:
                    ok, q = self.solver.solve_q7(
                        self.target, angle, self.q, analytical=self.analytical
                    )
                else:
                    solve = (
                        self.solver.solve_q4,
                        self.solver.solve_q5,
                        self.solver.solve_q6,
                    )[key - 3]
                    ok, q = solve(self.target, angle, self.q)
                if ok and self.hold_jumps.value and np.max(abs(q - self.q)) > np.pi / 6:
                    ok = False
                    failure = "Joint step exceeds 30°"
            else:
                q = self.q.copy()
                q[key] = angle
                self.target = self.solver.get_fk(q)
        else:
            return
        if key not in ("reset", "mode"):
            if ok:
                self.q = q
            else:
                self.play.value = False
        frames = self.solver.get_all_fk_mat(self.q)
        actual = frames[-1]
        pos = np.linalg.norm(actual[:3, 3] - self.target[:3, 3])
        rot = 2 * np.arcsin(
            np.clip(
                np.linalg.norm(actual[:3, :3] - self.target[:3, :3]) / np.sqrt(8), 0, 1
            )
        )
        with self.server.atomic():
            if intervals:
                self.scrub.value = self.index
            for i, link in enumerate(self.links):
                set_pose(link, frames[i])
                self.sliders[i].value = round(float(np.degrees(self.q[i])), 2)
            set_pose(self.tcp, actual)
            if key != "drag":
                set_pose(self.control, self.target)
            x, y, z = actual[:3, 3] * 1000
            self.metrics.content = (
                ("**Solved**" if ok else f"**{failure} · last pose held**")
                + f"  \nTCP (mm)   {x:.1f}  /  {y:.1f}  /  {z:.1f}  \nPosition error   {pos * 1000:.3g} mm  \nRotation error   {np.degrees(rot):.3g}°"
                + self.cost_report
            )

    def run(self):
        # Schedule frames against a clock, independent of GUI traffic and
        # solver runtime. A busy event queue must not starve animation ticks.
        period = 1 / 30
        last = time.monotonic()
        deadline = last + period
        while True:
            now = time.monotonic()
            if now >= deadline:
                if self.play.value:
                    self.update("tick", min(now - last, 0.1))
                last = now
                # Skip missed deadlines instead of replaying stale frames.
                deadline += period * (1 + int((now - deadline) / period))
            try:
                key, value = self.events.get(
                    timeout=max(0.0, deadline - time.monotonic())
                )
            except Empty:
                continue
            self.update(key, value)
            if key in ("reset", "mode"):
                last = time.monotonic()
                deadline = last + period


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--demo", choices=tuple(MODES), default="interactive")
    parser.add_argument(
        "--limits", choices=("default", "safe", "soft"), default="default"
    )
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument(
        "--closed-form",
        action="store_true",
        help="Use seed J4, J5, J6 and J7 without iteration or grid sampling",
    )
    methods.add_argument(
        "--analytical", action="store_true", help="Disable iterative IK"
    )
    methods.add_argument(
        "--interval",
        action="store_true",
        help="Search the seven-limit J4 intervals for TCP targets",
    )
    methods.add_argument(
        "--nearest",
        action="store_true",
        help="Refine weighted IK over all branches and display the estimated gap",
    )
    parser.add_argument("--geometry", choices=("urdf", "nominal"), default="urdf")
    args = parser.parse_args()
    server = ViserServer(host=args.host, port=args.port)
    try:
        Lab(
            server,
            Diana7Solver(args.limits, geometry=args.geometry),
            args.demo,
            args.analytical,
            closed_form=args.closed_form,
            interval=args.interval,
            nearest=args.nearest,
        ).run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
