"""SolverMetamorphysics against Newton's SolverMuJoCo: the same models, states, targets and forces, on a GPU and on the CPU.

  cd newton_solver; PYTHONPATH=.:../bindings/tds python tests/test_solver.py      (an environment with Newton)
"""

import functools
import os
import unittest
import warnings

import newton
import numpy as np
import warp as wp
from metamorphysics_newton import SolverMetamorphysics
from newton.solvers import SolverMuJoCo

wp.config.quiet = True
ASSETS = os.path.join(os.path.dirname(newton.__file__), "examples", "assets")
WORLDS, H = 32, 1 / 240


def ball_robot():
    """A trunk with two limbs, each on a ball joint and a hinge, in frames that are turned and shifted on both sides."""
    b = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(b)
    turn = lambda x, y, z, angle: wp.quat_from_axis_angle(wp.normalize(wp.vec3(x, y, z)), angle)  # noqa: E731
    trunk = b.add_link(xform=wp.transform((0, 0, 0.75), wp.quat_identity()))
    b.add_shape_box(trunk, hx=0.15, hy=0.1, hz=0.05, xform=wp.transform((0.03, 0, 0), wp.quat_identity()))
    joints = [b.add_joint_free(trunk, parent_xform=wp.transform((0.2, -0.1, 0.1), turn(1, 2, 3, 0.7)))]
    for side in (-1, 1):
        thigh, shin = b.add_link(), b.add_link()
        for link in (thigh, shin):
            b.add_shape_capsule(link, radius=0.04, half_height=0.12, xform=wp.transform((0, 0, -0.15), wp.quat_identity()))
        joints.append(b.add_joint_ball(trunk, thigh, parent_xform=wp.transform((0, 0.15 * side, 0), turn(1, 0, 1, 0.4)),
                                       child_xform=wp.transform((0, 0.01, 0.02), turn(0, 1, 1, -0.5)), armature=0.02,
                                       actuator_mode=newton.JointTargetMode.POSITION))  # fmt: skip
        for dof in range(b.joint_qd_start[-1], b.joint_qd_start[-1] + 3):
            b.joint_target_ke[dof], b.joint_target_kd[dof] = 60.0, 3.0
        joints.append(b.add_joint_revolute(thigh, shin, axis=(0, 1, 0), parent_xform=wp.transform((0, 0, -0.32), wp.quat_identity()),
                                           child_xform=wp.transform((0, 0, 0), turn(1, 0, 0, 0.2)), armature=0.02, target_ke=40.0,
                                           target_kd=2.0, limit_lower=-0.3, limit_upper=1.5))  # fmt: skip
    b.add_articulation(joints)
    for shape in range(b.shape_count):  # no self-collisions
        b.shape_collision_filter_pairs += [(other, shape) for other in range(shape)]
    return b


def asset(name, **options):
    b = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(b)
    (b.add_usd if name.endswith("usda") else b.add_mjcf)(os.path.join(ASSETS, name), **{"enable_self_collisions": False, **options})
    return b


ROBOTS = {"ant.usda": ("limbs", lambda: asset("ant.usda")), "humanoid.usda": ("limbs", lambda: asset("humanoid.usda")),
          "nv_ant.xml": ("general", lambda: asset("nv_ant.xml", ignore_names=["floor"])), "ball joints": ("limbs", ball_robot)}  # fmt: skip


def scene(robot, worlds=WORLDS, device="cuda:0"):
    b = newton.ModelBuilder()
    b.replicate(robot, worlds)
    b.add_ground_plane()
    return b.finalize(device=device)


@functools.cache
def model_of(name, device):
    return scene(ROBOTS[name][1](), device=device)


def lowest(model, state):
    """The height of the lowest point of every world, about."""
    shape = np.flatnonzero(model.shape_body.numpy() >= 0)
    X, q = model.shape_transform.numpy()[shape, :3], state.body_q.numpy()[model.shape_body.numpy()[shape]]
    u, w = q[:, 3:6], q[:, 6:]
    at = q[:, :3] + X + 2 * np.cross(u, np.cross(u, X) + w * X)
    heights = np.full(model.world_count, np.inf)
    np.minimum.at(heights, model.shape_world.numpy()[shape], at[:, 2] - 0.7 * model.shape_collision_radius.numpy()[shape])
    return heights


def within_limits(model):
    """The model's joint positions, moved into the joint limits: outside of them the robots would jump off the ground."""
    q = model.joint_q.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    for kind, at, dof in zip(model.joint_type.numpy(), model.joint_q_start.numpy(), model.joint_qd_start.numpy()):
        if kind in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC):
            q[at] = np.clip(q[at], lower[dof], upper[dof])
    return q


def start(model, seed=0, forces=False):
    """A state of every world on or just above the ground, with random velocities, targets and, if wanted, forces."""
    rng, n = np.random.default_rng(seed), model.world_count
    state, control = model.state(), model.control()
    state.joint_q.assign(within_limits(model))
    qd = rng.normal(0, 0.5, model.joint_dof_count).astype(np.float32)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    # the free joint's height is that of the world only if its frame is not turned: lift along the world's z in the joint's frame
    q = state.joint_q.numpy().reshape(n, -1)
    up = wp.quat_rotate_inv(wp.quat(*model.joint_X_p.numpy()[0, 3:]), wp.vec3(0, 0, 1))
    q[:, :3] -= np.outer(lowest(model, state) - rng.uniform(0, 0.02, n), np.array(up))
    state.joint_q.assign(q.ravel())
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    if getattr(control, "mujoco", None) is not None and getattr(control.mujoco, "ctrl", None) is not None and len(control.mujoco.ctrl):
        control.mujoco.ctrl.assign(rng.uniform(-0.3, 0.3, len(control.mujoco.ctrl)).astype(np.float32))
    if forces:
        mass = model.body_mass.numpy().reshape(n, -1).sum(1).mean()
        control.joint_f.assign(rng.normal(0, 0.3 * mass, model.joint_dof_count).astype(np.float32))
        state.body_f.assign((rng.normal(0, 1, (model.body_count, 6)) * mass * np.array([2, 2, 2, 0.3, 0.3, 0.3])).astype(np.float32))
    return state, control


def advance(solver, model, steps, dt=H, **options):
    a, control = start(model, **options)
    b = model.state()
    b.body_f.assign(a.body_f)
    for _ in range(steps):
        solver.step(a, b, control, None, dt)
        a, b = b, a
    return a


def difference(a, b, names=("joint_q", "joint_qd", "body_q", "body_qd")):
    """The largest difference of every world, over all quantities (the two quaternions of a rotation count as the same)."""
    worst = np.zeros(WORLDS)
    for name in names:
        x, y = (getattr(s, name).numpy().reshape(WORLDS, -1) for s in (a, b))
        worst = np.maximum(worst, np.minimum(np.abs(x - y), np.abs(x + y) if name.endswith("_q") else np.inf).max(1))
    return worst


class SolverTest(unittest.TestCase):

    def compare(self, name, device, steps, limit, **options):
        model = model_of(name, device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ours = SolverMetamorphysics(model)
            x = advance(ours, model, steps, **options)
        self.assertEqual(ours.engine, ROBOTS[name][0])
        y, still = advance(SolverMuJoCo(model), model, steps, **options), start(model, **options)[0]
        error, way = difference(x, y), difference(y, still)
        print(f"  {name}, {device}, {options}: difference after {steps} steps: median {np.median(error):.1e}, max {error.max():.1e}; the way there {np.median(way):.1e}")
        self.assertLess(np.median(error), limit)
        self.assertGreater(np.median(way), 100 * limit)

    def test_motion(self):
        for name in ROBOTS:
            for device in ("cuda:0", "cpu"):
                with self.subTest(robot=name, device=device):
                    self.compare(name, device, 20, 2e-3)

    def test_forces(self):
        for name in ROBOTS:
            with self.subTest(robot=name):
                self.compare(name, "cuda:0", 10, 5e-3, forces=True)

    def test_substeps_flags_and_graph(self):
        """4 substeps in the kernel, 4 calls without the states between, and both in a graph: the same."""
        model, flags = model_of("ant.usda", "cuda:0"), newton.StateFlags
        reference = advance(SolverMetamorphysics(model), model, 20)
        inside = SolverMetamorphysics(model, substeps=4)
        self.assertLess(np.median(difference(advance(inside, model, 5, dt=4 * H), reference)), 1e-3)
        calls = SolverMetamorphysics(model)
        a, control = start(model)
        before, b = a.joint_q.numpy(), model.state()
        with wp.ScopedCapture("cuda:0") as capture:
            for i in range(4):
                calls.step(a, a if i == 3 else b, control, None, H, state_in_flags=flags.ALL if i == 0 else flags.NONE,
                           state_out_flags=flags.ALL if i == 3 else flags.NONE)  # fmt: skip
        self.assertTrue((a.joint_q.numpy() == before).all())  # recorded, not run
        for _ in range(5):
            wp.capture_launch(capture.graph)
        self.assertLess(np.median(difference(a, reference)), 1e-3)

    def test_reset(self):
        model = model_of("ant.usda", "cuda:0")
        solver = SolverMetamorphysics(model)
        state = advance(solver, model, 10)
        old, mask = state.joint_q.numpy().reshape(WORLDS, -1), np.arange(WORLDS + 1) % 2 == 0
        solver.reset(state, wp.array(mask, dtype=wp.bool, device="cuda:0"))
        q, home, mask = state.joint_q.numpy().reshape(WORLDS, -1), model.joint_q.numpy().reshape(WORLDS, -1), mask[:-1]
        self.assertTrue((q[mask] == home[mask]).all() and (q[~mask] == old[~mask]).all())
        acceleration = np.abs(solver.qacc.numpy()).max(0)
        self.assertTrue((acceleration[mask] == 0).all() and (acceleration[~mask] > 0).all())

    def test_changed_model(self):
        """Without gravity a robot in the air keeps its momentum."""
        model = scene(asset("ant.usda"))
        solver = SolverMetamorphysics(model)
        heights = []
        for gravity in (None, (0.0, 0.0, 0.0)):
            if gravity:
                model.set_gravity(gravity)
                solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
            a, b = model.state(), model.state()
            q = a.joint_q.numpy().reshape(WORLDS, -1)
            q[:, 2] = 5
            a.joint_q.assign(q.ravel())
            for _ in range(24):
                solver.step(a, b, None, None, H)
                a, b = b, a
            mass, com = model.body_mass.numpy(), model.body_com.numpy()
            z = [wp.transform_point(wp.transform(*x), wp.vec3(*c))[2] for x, c in zip(a.body_q.numpy(), com)]
            heights.append(np.average(z[: len(z) // WORLDS], weights=mass[: len(z) // WORLDS]))
        self.assertAlmostEqual(heights[1] - heights[0], 9.81 / 2 * 0.1**2, delta=5e-3)

    def test_refusals(self):
        """What the engines do not simulate must not go unnoticed."""
        def ant(change=None, **options):
            model = scene(asset("ant.usda", **options), worlds=2)
            if change:
                name, value = change
                x = getattr(model, name).numpy()
                x[-1] = value
                getattr(model, name).assign(x)
            return model

        with self.assertRaisesRegex(NotImplementedError, "ground_only"):
            SolverMetamorphysics(ant(enable_self_collisions=True))
        SolverMetamorphysics(ant(enable_self_collisions=True), ground_only=True)
        with self.assertRaisesRegex(NotImplementedError, "differ in body_mass"):
            SolverMetamorphysics(ant(("body_mass", 7.0)))
        with self.assertRaisesRegex(NotImplementedError, "kinematic"):
            SolverMetamorphysics(ant(("body_flags", int(newton.BodyFlags.KINEMATIC))))
        particles = newton.ModelBuilder()
        particles.replicate(asset("ant.usda"), 2)
        particles.add_ground_plane()
        particles.add_particle((0, 0, 1), (0, 0, 0), 1.0)
        with self.assertRaisesRegex(NotImplementedError, "particles"):
            SolverMetamorphysics(particles.finalize(device="cuda:0"))
        with self.assertRaisesRegex(ValueError, "observable"):
            solver = SolverMetamorphysics(ant())
            solver.observables({solver.ObservableKind.BODY_QDD})
        with self.assertWarnsRegex(UserWarning, "general engine"):
            SolverMetamorphysics(model_of("nv_ant.xml", "cuda:0")).kernel(H)


if __name__ == "__main__":
    unittest.main()
