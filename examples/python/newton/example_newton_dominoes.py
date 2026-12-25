# SPDX-License-Identifier: Apache-2.0
"""Newton's version of dominoes.py (PEEL's "Dominos" as concentric rings), for comparing the two.

The scene is the one dominoes.py builds, from the same functions: 0.2 x 1 x 2 dominoes of mass 1, on
rings of radius 10 to 40 (or PEEL's spiral), num_x x num_z copies, the first domino of each ring pushed
with PEEL's 4 m/s and 4 rad/s, friction 0.1 for every pair. Newton runs Y-up here, like
Metamorphysics, so every position and orientation is used unchanged.

    python example_newton_dominoes.py                          # viewer
    python example_newton_dominoes.py 4 4 --viewer null --steps 600
    python example_newton_dominoes.py --solver vbd             # xpbd (default), vbd, mujoco, kamino

    python dominoes.py 4 4 --headless --steps 600              # the Metamorphysics side

A step is a frame of 1/60 s on both sides, as in dominoes.py. The solver settings are the ones
Newton's own domino example (newton/examples/contacts/example_domino_spiral.py) uses: XPBD with 10
substeps of 20 iterations; VBD, MuJoCo and Kamino with theirs. XPBD gets its stiffness from
substepping (see the note in example_newton_boxes.py), so the two are compared at the settings each
engine's authors use for this kind of scene, not at equal step counts.

The last lines printed are "N steps in X s (Y ms/step)" (stepping only, GPU synchronised) and the
same summary dominoes.py prints: how many dominoes have fallen and how much the fallen ones still move.
"""

import math
from pathlib import Path
import sys
import time

_PY = Path(__file__).resolve().parent.parent
for _p in (str(_PY), str(_PY / "common")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import video_capture

import numpy as np
import warp as wp

import newton
import newton.examples
import profiling
import dominoes_layout as dominoes

# Newton's example_domino_spiral.py settings per solver: substeps per 1/60 s frame.
SUBSTEPS = {"xpbd": 10, "vbd": 10, "mujoco": 10, "kamino": 5}
NATIVE_CONTACTS = {"mujoco", "kamino"}   # solvers that find their own contacts


class Example:
    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        self.profiler = profiling.StageProfiler(args.profile, "example_newton_dominoes.py", wp.synchronize, unit="frame")
        self.solver_name = args.solver
        self.frame_dt = 1.0 / args.hertz
        self.sim_substeps = args.substeps or SUBSTEPS[self.solver_name]
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0

        one = dominoes.spiral(args) if args.spiral else dominoes.rings(args)
        span = 2.0 * args.outer_radius + 10.0
        copies = [((x - (args.num_x - 1) / 2.0) * span, (z - (args.num_z - 1) / 2.0) * span)
                  for x in range(args.num_x) for z in range(args.num_z)]
        self.count = len(one) * len(copies)

        build_start = time.perf_counter()
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
        builder.rigid_gap = 0.001
        cfg = builder.default_shape_cfg
        cfg.mu = args.friction             # every shape the same: every pair gets it, whatever the mixing rule
        cfg.restitution = 0.0
        cfg.ke, cfg.kd, cfg.kf = (1.0e5 if self.solver_name == "vbd" else 1.0e4), 0.0, 1.0e3
        hx, hy, hz = dominoes.HALF
        cfg.density = 1.0 / (8.0 * hx * hy * hz)  # mass 1, as dominoes.py
        builder.add_ground_plane(cfg=cfg.copy())

        #   One scene is built once and stamped out per copy: Newton's add_body is far too slow to call
        #   per domino at this scale (see example_newton_boxes.py).
        scene = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
        scene.rigid_gap = builder.rigid_gap
        pushed_local = []
        for k, (pos, rot, pushed, ring) in enumerate(one):
            x, y, z, w = dominoes.quat_from_matrix(rot)
            body = scene.add_body(xform=wp.transform(p=wp.vec3(*[float(v) for v in pos]), q=wp.quat(x, y, z, w)))
            scene.add_shape_box(body, hx=hx, hy=hy, hz=hz, cfg=cfg.copy())
            if pushed:
                pushed_local.append((k, rot[:, 0]))
        first = builder.body_count
        for cx, cz in copies:
            builder.add_builder(scene, xform=wp.transform(p=wp.vec3(cx, 0.0, cz), q=wp.quat_identity()))
        if self.solver_name == "vbd":
            builder.color()
        self.model = builder.finalize()
        self.build_seconds = time.perf_counter() - build_start
        self.first = first

        if self.solver_name in NATIVE_CONTACTS:
            self.collision_pipeline, self.contacts = None, None
        else:
            self.collision_pipeline = newton.CollisionPipeline(self.model, broad_phase=args.broad_phase)
            self.contacts = self.collision_pipeline.contacts()
        if self.solver_name == "xpbd":
            self.solver = newton.solvers.SolverXPBD(self.model, iterations=args.solver_iterations or 20)
        elif self.solver_name == "vbd":
            self.solver = newton.solvers.SolverVBD(self.model, iterations=args.solver_iterations or 10,
                                                   rigid_compliant_alm=True)
        elif self.solver_name == "mujoco":
            self.solver = newton.solvers.SolverMuJoCo(self.model, njmax=8 * self.count, nconmax=8 * self.count,
                                                      cone="elliptic")
        else:
            config = newton.solvers.SolverKamino.Config.from_model(self.model)
            config.use_collision_detector = True
            self.solver = newton.solvers.SolverKamino(self.model, config=config)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        #   PEEL's push: 4 m/s along the line and 4 rad/s tipping it forward. body_qd is (linear, angular).
        qd = self.state_0.body_qd.numpy()
        per_copy = len(one)
        for c in range(len(copies)):
            for k, forward in pushed_local:
                spin = np.cross(np.array([0.0, 1.0, 0.0]), forward)
                qd[first + c * per_copy + k] = np.r_[4.0 * forward, 4.0 * spin]
        self.state_0.body_qd.assign(qd)
        #   Solvers in generalized coordinates (MuJoCo) read the free joints: carry the push into them.
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)

        self.viewer.set_model(self.model)
        distance = max(30.0, 1.6 * args.outer_radius * max(args.num_x, args.num_z))
        self.viewer.set_camera(pos=wp.vec3(0.6 * distance, 0.55 * distance, 0.6 * distance), pitch=-35.0, yaw=-135.0)

        self.graph = None
        if wp.get_device().is_cuda and not args.no_cuda_graph:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            if self.collision_pipeline is not None:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        with self.profiler.zone("physics"):
            if self.graph:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
        if self.profiler.enabled and self.contacts is not None:
            #   --profile's scene line: Newton's contacts are points, read back once per frame.
            points = int(self.contacts.rigid_contact_count.numpy()[0])
            for _ in range(self.sim_substeps):
                self.profiler.count_step(self.model.body_count, 0, -1, points)
        self.sim_time += self.frame_dt

    def render(self):
        with self.profiler.zone("render submission"):
            self.viewer.begin_frame(self.sim_time)
            self.viewer.log_state(self.state_0)
            self.viewer.end_frame()
        self.profiler.frame()

    def dominoes_state(self):
        """(positions, fallen) of the dominoes, as dominoes.py's summary computes them."""
        q = self.state_0.body_q.numpy()[self.first:].astype(np.float64)
        x, y, z, w = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        up_y = 2.0 * (y * z - w * x)      # world y of the local z axis, the tall one
        return q[:, :3], up_y < math.cos(math.radians(45.0))


def main():
    parser = newton.examples.create_parser()
    newton.examples.add_broad_phase_arg(parser)
    parser.set_defaults(broad_phase="sap")
    parser.add_argument("num_x", nargs="?", type=int, default=1, help="copies of the scene along X (default 1)")
    parser.add_argument("num_z", nargs="?", type=int, default=1, help="copies along Z (default 1)")
    parser.add_argument("--rounds", type=int, default=16, help="rings (default 16, as dominoes.py)")
    parser.add_argument("--spiral", action="store_true", help="PEEL's own spiral layout (at most 16 rounds)")
    parser.add_argument("--friction", type=float, default=0.1, help="friction of every pair (default 0.1)")
    parser.add_argument("--push-line", action=__import__("argparse").BooleanOptionalAction, default=True,
                        help="push the first domino of every ring (default) or of the first ring only")
    parser.add_argument("--hertz", type=float, default=60.0, help="steps (frames) per second (default 60)")
    parser.add_argument("--solver", choices=sorted(SUBSTEPS), default="xpbd")
    parser.add_argument("--substeps", type=int, default=0, help="substeps per step (default: the solver's, see top)")
    parser.add_argument("--solver-iterations", type=int, default=0, help="xpbd/vbd iterations (default 20/10)")
    parser.add_argument("--steps", type=int, default=-1,
                        help="stop after N steps (default -1: until the window is closed; 1200 with --viewer null)")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--profile", action="store_true", help=profiling.STAGE_PROFILE_HELP)
    profiling.add_tables_argument(parser)
    video_capture.add_arguments(parser)
    viewer, args = newton.examples.init(parser)
    video_capture.validate(args, parser, viewer=args.viewer == "gl", opengl=False)
    with video_capture.recording(args, args.hertz) as video:
        if args.video:
            viewer = video_capture.NewtonVideoViewer(viewer, video)
        if args.spiral and args.rounds > dominoes.SPIRAL_MAX_ROUNDS:
            parser.error("--spiral allows at most %d rounds" % dominoes.SPIRAL_MAX_ROUNDS)
        args.outer_radius = dominoes.SPIRAL_RADIUS if args.spiral else dominoes.INNER_RADIUS + (args.rounds - 1) * dominoes.RING_GAP

        example = Example(viewer, args)
        headless = args.viewer == "null"
        steps = args.steps if args.steps >= 0 else (1200 if headless else -1)
        print("Newton PEEL Dominos: %d x %d scenes, %d dominoes; friction %g; %s, %d substeps per step; built in %.2f s"
              % (args.num_x, args.num_z, example.count, args.friction, args.solver, example.sim_substeps,
                 example.build_seconds), flush=True)

        example.step()                      # the first step builds buffers and kernels: not timed
        wp.synchronize()
        frame, seconds, previous = 1, 0.0, None
        while (headless or viewer.is_running()) and (steps < 0 or frame < steps):
            if steps >= 0 and frame == steps - 1:
                previous = example.dominoes_state()[0]
            t0 = time.perf_counter()
            example.step()
            wp.synchronize()
            seconds += time.perf_counter() - t0
            example.render()
            frame += 1
            if not headless and frame % 60 == 0:
                print("t = %5.1f s: %d of %d fallen" % (frame * example.frame_dt, example.dominoes_state()[1].sum(),
                                                         example.count), flush=True)
        timed = max(frame - 1, 1)
        print("%d steps in %.2f s (%.2f ms/step)" % (timed, seconds, 1000.0 * seconds / timed), flush=True)
        now, down = example.dominoes_state()
        motion = np.linalg.norm(now - previous, axis=1)[down] if previous is not None else np.zeros(0)
        print("fallen: %d of %d%s" % (down.sum(), len(down), "" if not len(motion) else
              " | fallen ones still moving: mean %.3f mm, max %.3f mm per step" % (1000.0 * motion.mean(), 1000.0 * motion.max())))
        example.profiler.report()
        viewer.close()


if __name__ == "__main__":
    main()
