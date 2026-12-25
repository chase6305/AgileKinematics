"""Viser playground for the Diana 7. All scene edits run on the simulation thread."""

import argparse
import time
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np
from viser import ViserServer
from viser.transforms import SO3

from diana_7_solver import Diana7Solver

HOME = np.array([0.3, -0.3, 0.2, 1.8, -0.4, 1.0, -0.2])
MODES = {
    "interactive": "FK / IK",
    "j4": "Fixed TCP · J4",
    "j5": "Fixed TCP · J5",
    "j7": "Fixed TCP · J7",
    "trajectory": "TCP circle",
}


FIXED_JOINTS = {MODES[f"j{i}"]: i - 1 for i in (4, 5, 7)}


def circle(phase):
    return 0.055 * np.array([np.cos(phase) - 1, np.sin(phase), 0.0])


def set_pose(handle, t):
    handle.position = t[:3, 3]
    handle.wxyz = SO3.from_matrix(t[:3, :3]).wxyz


class Lab:
    def __init__(self, server, solver, demo, analytical=False, *, closed_form=False):
        self.analytical = analytical or closed_form
        self.search_mode = (
            "closed_form"
            if closed_form
            else "analytical"
            if analytical
            else "continuous"
        )
        self.server, self.solver = server, solver
        self.events = SimpleQueue()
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
        self.path = scene.add_spline_catmull_rom(
            "/circle",
            np.stack(
                [circle(t) for t in np.linspace(0, 2 * np.pi, 64, endpoint=False)]
            ),
            closed=True,
            color=(0, 160, 145),
            thickness=0.004,
        )
        gui.add_markdown(f"## Diana 7\n{solver.geometry} · {self.search_mode}")
        self.mode = gui.add_dropdown(
            "Experiment", tuple(MODES.values()), initial_value=MODES[demo]
        )
        self.hint = gui.add_markdown("")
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

    @staticmethod
    def camera(client):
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

    def update(self, key, value):
        mode = self.mode.value
        joint = FIXED_JOINTS.get(mode)
        fixed = joint is not None
        moving = mode == MODES["trajectory"]
        ok = True
        if key in ("reset", "mode"):
            if key == "reset":
                self.q = HOME.copy()
            self.target = self.solver.get_fk(self.q)
            self.anchor = self.target.copy()
            self.phase = 0.0
            self.play.value = False
            self.play.visible = moving
            self.path.visible = moving
            self.path.position = self.anchor[:3, 3]
            self.control.visible = not (fixed or moving)
            self.hint.content = (
                "Play a 55 mm radius circle in world XY."
                if moving
                else f"Move J{joint + 1} while keeping the TCP pose fixed."
                if fixed
                else "Drag the TCP arrows and rings or move a joint slider."
            )
            for i, slider in enumerate(self.sliders):
                slider.disabled = moving or (fixed and i != joint)
        elif key == "tick" and moving:
            self.phase += value * np.pi / 4
            self.target[:3, 3] = self.anchor[:3, 3] + circle(self.phase)
            ok, q = self.solver.get_ik(
                self.target, self.q, search_mode=self.search_mode
            )
        elif key == "drag" and not fixed and not moving:
            self.target = value
            ok, q = self.solver.get_ik(
                self.target, self.q, search_mode=self.search_mode
            )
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
                    solve = self.solver.solve_q4 if key == 3 else self.solver.solve_q5
                    ok, q = solve(self.target, angle, self.q)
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
            for i, link in enumerate(self.links):
                set_pose(link, frames[i])
                self.sliders[i].value = round(float(np.degrees(self.q[i])), 2)
            set_pose(self.tcp, actual)
            if key != "drag":
                set_pose(self.control, self.target)
            x, y, z = actual[:3, 3] * 1000
            self.metrics.content = (
                ("**Solved**" if ok else "**No solution · last pose held**")
                + f"  \nTCP (mm)   {x:.1f}  /  {y:.1f}  /  {z:.1f}  \nPosition error   {pos * 1000:.3g} mm  \nRotation error   {np.degrees(rot):.3g}°"
            )

    def run(self):
        last = time.monotonic()
        while True:
            try:
                key, value = self.events.get(timeout=1 / 30)
                self.update(key, value)
            except Empty:
                if self.play.value:
                    self.update("tick", min(time.monotonic() - last, 0.1))
            last = time.monotonic()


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
        help="Use seed J4, J5 and J7 without iteration or grid sampling",
    )
    methods.add_argument(
        "--analytical", action="store_true", help="Disable iterative IK"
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
        ).run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
