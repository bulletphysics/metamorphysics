"""Metamorphysics example: reusing Bullet 4's Dear ImGui Example Browser from Python
and registering a custom Python example alongside Bullet 4's C++ samples.

Run (from metamorphysics build dir on PYTHONPATH):
    PYTHONPATH=build-cpu python3 examples/python/example_browser_demo.py
"""
import argparse
import math
import os
from pathlib import Path
import sys

_COMMON = str(Path(__file__).resolve().parent / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import b4_browser as b4
from browser_examples import register_dashboard_examples


class PythonWaveGridExample:
    """Custom Python example added right into the Bullet 4 ImGui Example Browser."""

    def define_params(self, params):
        params.add_int("Grid Size", 8, 2, 16, True, "N x N grid of animated metallic spheres")
        params.add_float("Wave Speed", 3.0, 0.2, 10.0, False, "Oscillation angular speed")
        params.add_float("Amplitude", 1.2, 0.0, 3.0, False, "Wave height amplitude")
        params.add_bool("Color Cycle", True, False, "Animate sphere colors over time")
        params.add_button("Pulse Phase", "Shift the wave phase by pi/2")

    def setup(self, ctx):
        self.n = ctx.params.get_int("Grid Size", 8)
        self.phase = 0.0
        self.ids = []

        ctx.scene.add_marble_floor(24.0, 4.0, 0.5, 1)

        sphere_shape = ctx.scene.register_sphere(0.38)
        ctx.scene.set_shape_material(sphere_shape, b4.MaterialType.METAL, 0.16)

        spacing = 1.05
        half = 0.5 * (self.n - 1) * spacing
        for ix in range(self.n):
            for iz in range(self.n):
                x = ix * spacing - half
                z = iz * spacing - half
                inst = ctx.scene.add_instance(
                    sphere_shape, b4.Vec3(x, 1.5, z), b4.Quat(), b4.Vec3(0.30, 0.72, 0.92)
                )
                self.ids.append((inst, x, z))

        ctx.scene.commit_transforms()
        ctx.scene.set_camera(b4.Vec3(0.0, 1.5, 0.0), float(self.n) * 1.9 + 4.0, 38.0, -26.0, 1)
        ctx.scene.set_shadow_map_world_size(float(self.n) * 1.8 + 6.0)
        ctx.body_count = len(self.ids) + 1

    def step(self, ctx, dt):
        if ctx.params.consume_button("Pulse Phase"):
            self.phase += math.pi * 0.5
        speed = ctx.params.get_float("Wave Speed", 3.0)
        amp = ctx.params.get_float("Amplitude", 1.2)
        color_cycle = ctx.params.get_bool("Color Cycle", True)
        t = ctx.sim_time * speed + self.phase

        for inst, x, z in self.ids:
            r = math.hypot(x, z)
            y = 1.8 + amp * math.sin(r * 0.85 - t)
            ctx.scene.set_transform(inst, b4.Vec3(x, y, z), b4.Quat())
            if color_cycle:
                u = 0.5 + 0.5 * math.sin(r * 0.6 - t)
                ctx.scene.set_color(inst, b4.Vec3(0.25 + 0.65 * u, 0.55 + 0.35 * (1.0 - u), 0.90 - 0.50 * u))

        ctx.scene.commit_transforms()
        ctx.status_text = f"Python wave: {self.n}x{self.n} spheres, t={ctx.sim_time:.2f}s"

    def help_text(self):
        return "Custom Python example registered into Bullet 4's ImGui Example Browser."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="Python Wave Grid")
    parser.add_argument("--b4", default="", help="Open a .b4 FlatBuffers scene/replay dump (zero physics required)")
    parser.add_argument(
        "--open",
        default="",
        help="Open / import a .b4, MuJoCo .xml, .urdf, or github:org/repo/branch/model.xml URL",
    )
    parser.add_argument(
        "--viewer",
        choices=("auto", "tiny", "pathtracer"),
        default="auto",
        help="Renderer: auto (CUDA Path Tracer if >=40 FPS, else OpenGL 3), tiny (OpenGL 3), or pathtracer",
    )
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--screenshot", default="")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Run physics on the CPU backend (World(device='cpu'))")
    parser.add_argument(
        "--broadphase",
        choices=("sap", "lbvh", "dbvh"),
        default=None,
        help="Initial broadphase ('dbvh' is CPU-only)",
    )
    parser.add_argument(
        "--compare",
        "--backends",
        dest="compare",
        action="store_true",
        help="Enable optional multi-engine Physics Stage Labs & Side-by-Side Comparison (Newton STEEL / MuJoCo-Warp)",
    )
    args = parser.parse_args()

    browser = b4.ExampleBrowser()
    browser.add_builtin_examples()
    browser.add_example(
        "Metamorphysics (Python)",
        "Python Wave Grid",
        "Custom Python example driving Bullet 4's Dear ImGui Example Browser",
        PythonWaveGridExample,
    )
    register_dashboard_examples(browser)
    # Register File I/O plugin (.b4 / MuJoCo XML / URDF / LeRobot v3) whenever flatbuffers is installed
    file_io_plugin = None
    try:
        from b4_io.studio_io_plugin import StudioFileIOPlugin

        file_io_plugin = StudioFileIOPlugin()
        browser.add_plugin(file_io_plugin)
    except ImportError:
        pass

    if args.compare:
        from backends.browser_compare import PhysicsBackendsPlugin

        browser.add_plugin(PhysicsBackendsPlugin())

    opts = b4.BrowserOptions()
    opts.title = "Metamorphysics + Bullet 4 Studio"
    opts.start_sample = args.sample
    opts.b4_file = args.b4
    if args.open:
        if file_io_plugin is not None:
            err = file_io_plugin.handle_open(args.open)
            if err:
                print(f"[FileIO] {err}")
            else:
                # Start directly on the newly imported/opened scene
                opts.start_sample = Path(args.open.split("?")[0]).name
        elif args.open.lower().endswith(".b4"):
            opts.b4_file = args.open
    opts.path_tracer = args.viewer == "pathtracer"
    opts.auto_path_tracer = args.viewer == "auto"
    opts.min_path_tracer_fps = 40.0
    opts.theme = 1 if args.theme == "light" else 0
    opts.steps = args.steps
    if args.broadphase is not None:
        opts.broadphase = {"sap": 0, "lbvh": 1, "dbvh": 2}[args.broadphase]
    opts.screenshot = args.screenshot
    opts.headless = args.headless
    b4_examples = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "bullet4", "examples"))
    if os.path.isdir(b4_examples):
        opts.data_dir = b4_examples

    browser.run(opts)


if __name__ == "__main__":
    main()
