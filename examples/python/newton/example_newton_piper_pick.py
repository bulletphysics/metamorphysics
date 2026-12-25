# SPDX-License-Identifier: Apache-2.0
"""Newton's version of piper_pick.py, for comparing the two: AgileX Piper arms pick a 2 cm, 5 g cube.

The robot is the one piper_pick.py builds, from the same data (piper_pick_assets.PiperModel): URDF
masses and principal inertias, link6 merged with the gripper housing, 26-direction support hulls of the
link meshes, two box proxies per finger, a table with four legs, the cube on it. The arm follows the
same authored pick (piper_pick.PiperScene's clock: wait, reach, grip, settle, lift, then a hold during
which it swings about its base) from the same IK poses, written as joint targets on the GPU every step.
The jaws close force-limited, --grip-force per jaw (2 N, as piper_pick.py).

    python example_newton_piper_pick.py                                  # viewer, MuJoCo solver
    python example_newton_piper_pick.py --viewer null 32 32 --check
    python example_newton_piper_pick.py --solver xpbd                    # or Newton's XPBD (does not hold the cube)

    python piper_pick.py 32 32 --exit-when-done          # the Metamorphysics side

A step is --dt (1/240 s) on both sides. Newton solves it in --substeps substeps: MuJoCo (Newton's
solver for its own robot and grasping examples, with its contact settings from example_robot_panda_hydro)
or XPBD. Each setup is a Newton world of its own (ModelBuilder.replicate), Newton's way of batching
environments: worlds do not collide with each other; the ground is shared.

Friction: Bullet multiplies the two bodies' coefficients, MuJoCo takes the larger and XPBD the mean, so
the coefficients are set per solver to give the pairs that matter piper_pick.py's values: finger-cube 1.8
(1.5 x 1.2), cube-table 0.96 (1.2 x 0.8).

The last line of the run is "N steps in X s (Y ms/step)" (stepping only, GPU synchronised).
"""

import argparse
import math
import time
import sys
from pathlib import Path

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
from piper_pick import (PiperScene, TABLE_TOP, CUBE_SIDE, CUBE_MASS, PICK_X, PICK_Z, LIFT, WAIT_SECONDS,
                        SETTLE_SECONDS, REACH_SECONDS, GRIP_SECONDS, LIFT_SECONDS, HOLD_SECONDS, HOLD_ROTATE)
from piper_pick_assets import PiperModel, assets, transform

# Per solver: substeps per --dt step, and the friction of finger, cube and table so that the pairs come out
# at piper_pick.py's finger-cube 1.8 and cube-table 0.96 under the solver's mixing rule.
SUBSTEPS = {"mujoco": 2, "xpbd": 8}
#   Joint drive gains (target_ke, target_kd) of the arm and the jaws. MuJoCo's are a PD force, as in Newton's
#   example_robot_panda_hydro, force-limited by effort_limit; XPBD turns target_ke into a compliance applied in
#   every substep, which needs far stiffer values to follow the trajectory at all.
#   With XPBD the grasp is not reliable: at these gains the arm follows and the cube is lifted but slides
#   down between the jaws; softer, the jaws never close, stiffer, the cube is flung off (--check fails).
GAINS = {"mujoco": dict(arm=(650.0, 100.0), jaw=(100.0, 20.0)),
         "xpbd": dict(arm=(1.0e6, 0.0), jaw=(1.0e5, 0.0))}
FRICTION = {"mujoco": dict(finger=1.8, cube=0.96, table=0.96, link=0.6),     # max(a, b)
            "xpbd": dict(finger=2.64, cube=0.96, table=0.96, link=0.6)}      # (a + b) / 2


class Script:
    """piper_pick.py's pick, hold and release clock - PiperScene's methods, which only read the arguments."""
    segments = PiperScene.segments
    pick_seconds = PiperScene.pick_seconds
    period = PiperScene.period
    forward_clock = PiperScene.forward_clock
    authored_time = PiperScene.authored_time
    hold_yaw = PiperScene.hold_yaw
    hold_start = PiperScene.hold_start

    def __init__(self, args):
        self.args = args


@wp.func
def smooth(x: float):
    u = wp.clamp(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@wp.kernel
def motors(t: float, yaw: float, q: wp.array(dtype=float), coords: wp.array(dtype=int), target: wp.array(dtype=float)):
    """piper_pick_gpu.py's trajectory, as absolute joint targets: 6 arm joints then the 2 jaws per setup."""
    i = wp.tid()
    axis = i % 8
    value = float(0.0)
    if axis < 6:
        hover, pick = q[axis], q[6 + axis]
        if t < 3.3:
            value = hover + (pick - hover) * smooth((t - 0.7) / 1.8)
        else:
            value = pick + (hover - pick) * smooth((t - 3.3) / 1.7)
        if axis == 0:
            value = value + yaw
    else:
        value = 0.025 * (1.0 - smooth((t - 2.5) / 0.65))
        if axis == 7:
            value = -value
    target[coords[i]] = value


class Example:
    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        self.script = Script(args)
        self.profiler = profiling.StageProfiler(args.profile, "example_newton_piper_pick.py", wp.synchronize)
        self.sim_substeps = args.substeps or SUBSTEPS[args.solver]
        self.sim_dt = args.dt / self.sim_substeps
        self.piper = PiperModel(assets(args.asset_dir))
        m = self.piper
        self.qpick = m.ik(np.array([PICK_X, 0, PICK_Z]), np.array([0, 1.6, -.8, 0, .8, 0]))
        self.qhover = m.ik(np.array([PICK_X, 0, PICK_Z + LIFT]), self.qpick)
        friction = FRICTION[args.solver]

        build_start = time.perf_counter()
        robot = self.setup_builder(friction)
        count = args.dim_x * args.dim_y
        offsets = [((x - (args.dim_x - 1) / 2) * 1.9, (y - (args.dim_y - 1) / 2) * 1.5)
                   for y in range(args.dim_y) for x in range(args.dim_x)]
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        builder.replicate(robot, count, xforms=[wp.transform(wp.vec3(ox, oy, 0.0), wp.quat_identity()) for ox, oy in offsets])
        ground = newton.ModelBuilder.ShapeConfig(mu=friction["table"])
        builder.add_ground_plane(cfg=ground)
        self.model = builder.finalize()
        self.build_seconds = time.perf_counter() - build_start
        self.count = count
        self.offsets = offsets

        #   Per setup: its 8 actuated joints (six hinges, two jaws), and where its cube and link6 bodies are.
        #   Joint targets are laid out like the joint coordinates (newton.use_coord_layout_targets), where the
        #   cube's free joint takes 7 entries but only 6 velocity dofs: index by coordinate, not by dof.
        joints_per = robot.joint_count
        q_start = self.model.joint_q_start.numpy()
        dofs, q0 = [], self.model.joint_q.numpy()
        for e in range(count):
            for k, local in enumerate(self.actuated):
                j = e * joints_per + local
                dofs.append(int(q_start[j]))
                q0[q_start[j]] = self.qhover[k] if k < 6 else (0.025 if k == 6 else -0.025)
        self.dofs = wp.array(np.asarray(dofs, np.int32), dtype=int)
        self.trajectory = wp.array(np.r_[self.qhover, self.qpick].astype(np.float32), dtype=float)
        bodies_per = robot.body_count
        self.cube_bodies = np.array([e * bodies_per + self.cube_local for e in range(count)])
        self.link6_bodies = np.array([e * bodies_per + self.link6_local for e in range(count)])

        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.model.joint_q.assign(q0)
        self.state_0.joint_q.assign(q0)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.control.joint_target_q.assign(q0)

        self.collision_pipeline = newton.CollisionPipeline(self.model, broad_phase="sap")
        self.contacts = self.collision_pipeline.contacts()
        if args.solver == "mujoco":
            self.solver = newton.solvers.SolverMuJoCo(
                self.model, use_mujoco_contacts=False, solver="newton", integrator="implicitfast", cone="elliptic",
                njmax=64 * count, nconmax=64 * count, iterations=15, ls_iterations=100, impratio=1000.0)
        else:
            self.solver = newton.solvers.SolverXPBD(self.model, iterations=args.solver_iterations or 4)

        self.viewer.set_model(self.model)
        side = max(args.dim_x * 1.9, args.dim_y * 1.5)
        self.viewer.set_camera(pos=wp.vec3(-0.9 - 0.7 * side, -0.9 - 0.5 * side, 1.2 + 0.45 * side), pitch=-25.0, yaw=35.0)

        self.graph = None
        if wp.get_device().is_cuda and not args.no_cuda_graph:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        self.samples = []

    def setup_builder(self, friction):
        """One setup: table, robot (an articulation, fixed base) and cube, built at joint angles 0."""
        m, a = self.piper, self.args
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        static = newton.ModelBuilder.ShapeConfig(mu=friction["table"])
        b.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, .6), wp.quat_identity()), hx=.75, hy=.5, hz=.025, cfg=static)
        for lx in (-.65, .65):
            for ly in (-.4, .4):
                b.add_shape_box(-1, xform=wp.transform(wp.vec3(lx, ly, .29), wp.quat_identity()), hx=.05, hy=.05, hz=.29, cfg=static)

        base = transform([-.35, 0, TABLE_TOP])
        fk0 = m.fk(np.zeros(6), opening=0.0)
        directions = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
        bodies, poses, shapes = {}, {}, []
        for name, link in m.links.items():
            pose_t = base @ fk0[name] @ link['com']              # body frame: the link's principal COM frame
            poses[name] = pose_t
            body = b.add_link(xform=wp.transform(*_xform(pose_t)), mass=float(link['mass']),
                              inertia=wp.mat33(*np.diag(link['inertia']).ravel()), com=wp.vec3(0.0, 0.0, 0.0),
                              lock_inertia=True)
            bodies[name] = body
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0,
                                                  mu=friction["finger"] if name in ("link7", "link8") else friction["link"])
            if name in ("link7", "link8"):
                for center, half in [([0, -.011, .002], [.012, .011, .002]), ([0, -.0485, .012], [.014, .0265, .006])]:
                    local = np.linalg.inv(link['com']) @ transform(center)
                    shapes.append(b.add_shape_box(body, xform=wp.transform(*_xform(local)), hx=half[0], hy=half[1],
                                                  hz=half[2], cfg=cfg))
            else:
                vertices = np.asarray(link['mesh'].vertices)
                hull = vertices[np.unique(np.argmax(vertices @ directions.T, axis=0))]
                import trimesh
                h = trimesh.convex.convex_hull(hull)
                shapes.append(b.add_shape_convex_hull(body, mesh=newton.Mesh(np.asarray(h.vertices, np.float32),
                                                                             np.asarray(h.faces, np.int32).ravel()),
                                                      cfg=cfg))
        bodies['gripper_base'], poses['gripper_base'] = bodies['link6'], poses['link6']
        #   The robot's links do not collide with each other (as piper_pick.py's filter), nor with the table it
        #   stands on.
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                b.add_shape_collision_filter_pair(shapes[i], shapes[j])

        joints = [b.add_joint_fixed(-1, bodies['base_link'], parent_xform=wp.transform(*_xform(poses['base_link'])),
                                    child_xform=wp.transform_identity())]
        self.actuated = []
        for joint in m.joints:
            if joint['kind'] == 'fixed':
                continue                                   # the housing is merged with the flange
            pa, cb = bodies[joint['parent']], bodies[joint['child']]
            frame = base @ fk0[joint['parent']] @ joint['origin']
            parent_x = wp.transform(*_xform(np.linalg.inv(poses[joint['parent']]) @ frame))
            child_x = wp.transform(*_xform(np.linalg.inv(poses[joint['child']]) @ frame))
            axis = wp.vec3(*[float(v) for v in joint['axis']])
            lo, hi = joint['limits']
            if joint['kind'] == 'revolute':
                j = b.add_joint_revolute(pa, cb, parent_xform=parent_x, child_xform=child_x, axis=axis,
                                         target_ke=GAINS[a.solver]["arm"][0], target_kd=GAINS[a.solver]["arm"][1],
                                         effort_limit=35.0, armature=0.1,
                                         limit_lower=lo, limit_upper=hi, collision_filter_parent=True)
            else:
                j = b.add_joint_prismatic(pa, cb, parent_xform=parent_x, child_xform=child_x, axis=axis,
                                          target_ke=GAINS[a.solver]["jaw"][0], target_kd=GAINS[a.solver]["jaw"][1],
                                          effort_limit=a.grip_force, armature=0.5,
                                          limit_lower=lo, limit_upper=hi, collision_filter_parent=True)
            self.actuated.append(len(joints))
            joints.append(j)
        b.add_articulation(joints)
        self.link6_local = bodies['link6']

        cube_cfg = newton.ModelBuilder.ShapeConfig(density=CUBE_MASS / CUBE_SIDE ** 3, mu=friction["cube"])
        cube = b.add_body(xform=wp.transform(wp.vec3(-.35 + PICK_X, 0.0, TABLE_TOP + .0101), wp.quat_identity()))
        b.add_shape_box(cube, hx=CUBE_SIDE / 2, hy=CUBE_SIDE / 2, hz=CUBE_SIDE / 2, cfg=cube_cfg)
        self.cube_local = cube
        return b

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self, t):
        with self.profiler.zone("piper control"):
            wp.launch(motors, dim=8 * self.count,
                      inputs=[self.script.authored_time(t), self.script.hold_yaw(t), self.trajectory, self.dofs,
                              self.control.joint_target_q])
        with self.profiler.zone("physics"):
            if self.graph:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
        if self.profiler.enabled:
            points = int(self.contacts.rigid_contact_count.numpy()[0])
            for _ in range(self.sim_substeps):
                self.profiler.count_step(self.model.body_count, 8 * self.count, -1, points)

    def render(self, t):
        with self.profiler.zone("render submission"):
            self.viewer.begin_frame(t)
            self.viewer.log_state(self.state_0)
            self.viewer.end_frame()

    def measure(self, t):
        """Cube height above its table and its place between the jaws, per setup (piper_pick.py's checks)."""
        q = self.state_0.body_q.numpy()
        rows = []
        link6_com = self.piper.links['link6']['com']
        for e, (cube, link6) in enumerate(zip(self.cube_bodies, self.link6_bodies)):
            p = q[cube, :3]
            body = np.eye(4)
            body[:3, :3] = _matrix(q[link6, 3:7])
            body[:3, 3] = q[link6, :3]
            tool = body @ np.linalg.inv(link6_com) @ transform([0, 0, .1358])
            relative = (np.linalg.inv(tool) @ np.r_[p, 1])[:3]
            rows.append(dict(setup=e, time=t, cube_height=float(p[2] - TABLE_TOP), cube_in_tool=relative.tolist()))
        if not np.isfinite(q).all():
            raise RuntimeError(f"Nonfinite body state at t={t:.3f}")
        self.samples.extend(rows)

    def check(self):
        hold_end = self.script.pick_seconds + self.args.hold_seconds
        failed = []
        for e in range(self.count):
            rows = [r for r in self.samples if r['setup'] == e and self.script.hold_start <= r['time'] <= hold_end]
            if not rows:
                raise AssertionError(f"Run at least {self.script.hold_start + .5:.1f} seconds to validate the hold phase.")
            height = min(r['cube_height'] for r in rows)
            drift = max(r['cube_height'] for r in rows) - height
            centered = all(abs(r['cube_in_tool'][0]) < .02 and abs(r['cube_in_tool'][1]) < .02
                           and -.04 < r['cube_in_tool'][2] < .015 for r in rows)
            if height < .065 or drift > .015 or not centered:
                failed.append(f"setup {e}: height={height:.4f}, hold drift={drift:.4f}, centered={centered}")
        if failed:
            raise AssertionError(f"{len(failed)} of {self.count} setups did not hold the cube: " + "; ".join(failed[:5]))
        print(f"PASS: every cube ({self.count}) lifted and held by the gripper.", flush=True)


def _xform(t):
    """(vec3, quat) of a 4x4 transform."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(t[:3, :3]).as_quat()
    return wp.vec3(*[float(v) for v in t[:3, 3]]), wp.quat(float(x), float(y), float(z), float(w))


def _matrix(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def main():
    parser = newton.examples.create_parser()
    parser.add_argument('--asset-dir', help='Asset cache; first run downloads pinned AgileX/Bullet files')
    parser.add_argument('dim_x', nargs='?', type=int, default=1, help='setups along X (default 1)')
    parser.add_argument('dim_y', nargs='?', type=int, default=1, help='setups along Y (default 1)')
    parser.add_argument('--solver', choices=sorted(SUBSTEPS), default='mujoco')
    parser.add_argument('--dt', type=float, default=1 / 240)
    parser.add_argument('--substeps', type=int, default=0, help='substeps per step (default: mujoco 2, xpbd 8)')
    parser.add_argument('--solver-iterations', type=int, default=0, help='xpbd iterations (default 4)')
    parser.add_argument('--grip-force', type=float, default=2, help='Force limit per jaw in newtons')
    parser.add_argument('--seconds', type=float, default=None,
                        help='Simulated time (viewer default: until it is closed; otherwise pick + hold seconds)')
    parser.add_argument('--reach-seconds', type=float, default=REACH_SECONDS)
    parser.add_argument('--grip-seconds', type=float, default=GRIP_SECONDS)
    parser.add_argument('--lift-seconds', type=float, default=LIFT_SECONDS)
    parser.add_argument('--hold-seconds', type=float, default=HOLD_SECONDS)
    parser.add_argument('--hold-rotate', type=float, default=HOLD_ROTATE)
    parser.add_argument('--loop', action='store_true')
    parser.add_argument('--check', action='store_true', help='assert every cube is held above its table during the hold')
    parser.add_argument('--exit-when-done', action='store_true', help='end after one pick (or --seconds)')
    parser.add_argument('--no-cuda-graph', action='store_true')
    parser.add_argument('--profile', action='store_true', help=profiling.STAGE_PROFILE_HELP)
    profiling.add_tables_argument(parser)
    video_capture.add_arguments(parser)
    viewer, args = newton.examples.init(parser)
    video_capture.validate(args, parser, viewer=args.viewer == "gl", opengl=False)
    with video_capture.recording(args, 1.0 / (max(1, round(1 / (60 * args.dt))) * args.dt)) as video:
        if args.video:
            viewer = video_capture.NewtonVideoViewer(viewer, video)
        headless = args.viewer == 'null'
        forever = args.seconds is None and not (args.exit_when_done or args.check or headless)
        if args.seconds is None:
            pick = WAIT_SECONDS + SETTLE_SECONDS + args.reach_seconds + args.grip_seconds + args.lift_seconds
            args.seconds = 2 * (2 * pick + args.hold_seconds) if args.loop else pick + args.hold_seconds
        if min(args.dim_x, args.dim_y) < 1 or args.dt <= 0 or args.grip_force <= 0:
            parser.error('positive dimensions, time step and grip force are required')

        example = Example(viewer, args)
        print(f"Newton Piper: {args.dim_x} x {args.dim_y} setups, {example.model.body_count} bodies; {args.solver}, "
              f"{example.sim_substeps} substeps per step of {args.dt:g} s; built in {example.build_seconds:.2f} s", flush=True)
        steps = None if forever else math.ceil(args.seconds / args.dt)
        measure_every = max(1, round(.25 / args.dt))
        draw_every = max(1, round(1 / (60 * args.dt)))
        example.step(0.0)                   # the first step builds buffers and kernels: not timed
        wp.synchronize()
        i, seconds = 1, 0.0
        while (steps is None or i < steps) and (headless or viewer.is_running()):
            t0 = time.perf_counter()
            example.step(i * args.dt)
            wp.synchronize()
            seconds += time.perf_counter() - t0
            i += 1
            if args.check and i % measure_every == 0:
                example.measure(i * args.dt)
            if not headless and i % draw_every == 0:
                example.render(i * args.dt)
            example.profiler.frame()
        timed = max(i - 1, 1)
        print(f"{timed} steps in {seconds:.2f} s ({1000 * seconds / timed:.3f} ms/step)", flush=True)
        example.profiler.report()
        if args.check:
            example.check()
        viewer.close()


if __name__ == "__main__":
    main()
