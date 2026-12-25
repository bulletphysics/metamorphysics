"""Run with the installed CPU module, or MMP_TEST_BACKEND=cuda on an idle GPU."""

import importlib
import importlib.machinery
import importlib.util
import itertools
import os
import sys
import unittest

import numpy as np

# Prefer the CTest build over an installed editable extension.
backend = os.getenv("MMP_TEST_BACKEND", "cpu")
name = {"cuda": "metamorphysics", "cpu": "metamorphysics_cpu"}[backend]
spec = importlib.machinery.PathFinder.find_spec(name, os.getenv("PYTHONPATH", "").split(os.pathsep))
if spec is not None and name not in sys.modules:
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
mmp = importlib.import_module(name)


def world():
    w = mmp.World(max_bodies=32)
    w.set_solver("primal_newton")
    w.set_gravity([0, 0, 0])
    w.set_angular_damping(1)
    return w


def velocities(w):
    w.synchronize()
    layout = mmp.struct_layout["MMP_RigidBodyData"]
    data = mmp.download_device(w.bodies_ptr, w.num_bodies * layout["size"])
    return np.hstack([np.ndarray((w.num_bodies, 3), np.float32, buffer=data,
                                 offset=layout[name], strides=(layout["size"], 4))
                      for name in ("linVel", "angVel")]).astype(float)


def impact(first="sphere", second="sphere", y=0., friction=0., speed=1., distance=.199):
    w = world()
    for name, mass, pos, v in [(first, 1., [0, y, 0], speed), (second, 2., [distance, 0, 0], -.5 * speed)]:
        shape = {"box": lambda: w.register_box_shape(.1, .1, .1),
                 "sphere": lambda: w.register_sphere_shape(.1),
                 "capsule": lambda: w.register_capsule_shape(.1, .08)}[name]()
        w.add_body(mass, pos, shape=shape, linear_velocity=[v, 0, 0],
                   friction=friction, local_inertia=[.006 * mass] * 3)
    w.finalize()
    return w


class PrimalNewtonTests(unittest.TestCase):
    def test_sphere_analytic(self):
        w = impact()
        w.step(.005)
        # One frictionless normal. Closed form with solimp=.95 at depth .001.
        impulse = .95 / 1.5 * .005 * (1.5 * 2 / (.95 * .02) + .001 / (.95 * .02**2))
        np.testing.assert_allclose(velocities(w)[:, 0], [1 - impulse, -.5 + impulse / 2], atol=3e-6)

    def test_dense_active_sets(self):
        # Independent 12-DOF solve. Enumerate all 16 sets of active pyramid
        # edges instead of taking any Newton or CG steps.
        for y in (.045, -.075):
            w = impact("sphere", "box", y, friction=.7)
            w.step(.005)
            mu = .7**2
            n = np.array([-1., 0, 0])
            axes = [n + sign * mu * t for t in np.eye(3)[1:] for sign in (1, -1)]
            j = np.array([np.r_[d, np.cross([.0995, 0, 0], d), -d,
                                np.cross([-.0995, y, 0], -d)] for d in axes])
            mass = np.diag([1]*3 + [.006]*3 + [2]*3 + [.012]*3)
            free = np.r_[1., np.zeros(5), -.5, np.zeros(5)]
            bias = .005 * ((j @ free) * 2 / (.95 * .02) - .001 / (.95 * .02**2))
            weight = .95 / (.05 * 1.5 * 2 * mu**2 * (1 + mu**2))
            for mask in itertools.product([False, True], repeat=4):
                active = np.array(mask)
                a = j[active]
                dv = np.linalg.solve(mass + weight * a.T @ a, -weight * a.T @ bias[active])
                if np.array_equal(j @ dv + bias < 0, active):
                    break
            else:
                self.fail("no consistent active set")
            self.assertGreater(abs(dv[5]), .1)
            self.assertGreater(abs(dv[11]), .1)
            np.testing.assert_allclose(velocities(w).ravel(), free + dv, atol=6e-5)

    def test_pair_momentum_and_shapes(self):
        for a, b in [("box", "box"), ("capsule", "box"), ("capsule", "sphere"), ("box", "sphere")]:
            with self.subTest(shapes=(a, b)):
                w = impact(a, b, friction=.8)
                w.step(.005)
                v = velocities(w)
                self.assertGreater(w.num_contacts, 0)
                self.assertLess(v[0, 0], .6)
                self.assertGreater(v[1, 0], -.3)
                np.testing.assert_allclose(v[0, :3] + 2 * v[1, :3], 0, atol=2e-5)

    def test_separating_and_free_motion(self):
        w = impact(speed=-1.)
        w.step(.005)
        np.testing.assert_allclose(velocities(w)[:, 0], [-1., .5], atol=1e-6)
        w.set_gravity([0, -10, 0])
        w.step(.005)
        np.testing.assert_allclose(velocities(w)[:, 1], -.05, atol=1e-6)

    def test_coupled_chain(self):
        w = world()
        shape = w.register_sphere_shape(.1)
        for i in range(3):
            w.add_body(1, [i * .199, 0, 0], shape=shape, friction=0, linear_velocity=[float(i == 0), 0, 0])
        w.finalize()
        w.step(.005)
        # Both contacts must be coupled through the middle body in this step.
        v = velocities(w)[:, 0]
        self.assertGreater(v[2], .12)
        self.assertAlmostEqual(v.sum(), 1., places=5)

    def test_stack_and_sliding_friction(self):
        for mu in (0., .8):
            w = world()
            w.set_gravity([0, -9.81, 0])
            ground = w.register_box_shape(2, .1, 2)
            w.add_body(0, [0, -.1, 0], shape=ground, friction=mu)
            shape = w.register_box_shape(.1, .1, .1)
            for i in range(3):
                w.add_body(1, [0, .1 + i*.2, 0], shape=shape, linear_velocity=[.1, 0, 0], friction=mu)
            w.finalize()
            for _ in range(160):
                w.step(.005)
            pos = np.array(w.get_positions()).reshape(-1, 3)
            np.testing.assert_allclose(pos[0], [0, -.1, 0], atol=1e-6)
            np.testing.assert_allclose(pos[1:, 1], [.1, .3, .5], atol=.01)
            self.assertLess(abs(pos[1, 0] - (.08 if not mu else 0)), .015)

    def test_speculative_rest_offset(self):
        # Three millimetres of air. With a 1 mm stand-off the contact may
        # close by 2 mm in this step. Compliance permits a small overshoot.
        for speed in (.1, 1.):
            w = impact("box", "box", distance=.203, speed=speed)
            w.set_primal_newton(rest_offset=.001)
            w.set_speculative_contacts(convex=.005)
            w.step(.005)
            self.assertGreater(w.num_contacts, 0)
            if speed == .1:
                np.testing.assert_allclose(velocities(w)[:, 0], [.1, -.05], atol=1e-6)
            else:
                gap = np.diff(np.asarray(w.get_positions())[::3])[0] - .2
                self.assertAlmostEqual(gap, .001, delta=.0001)

    def test_external_count_and_step(self):
        source = impact()
        source.step(.005)
        source.synchronize()
        # The external manifold supplies the only contact in the target world.
        # Zeroing the device count must suppress the stale record.
        for staged, count in itertools.product((True, False), (0, 1)):
            w = impact(distance=.25)
            mmp.upload_device(source.contact_count_ptr, np.array([count], np.int32))
            if staged:
                w.solve_and_integrate(1, source.contacts_ptr, dt=.005, contact_count_ptr=source.contact_count_ptr)
            else:
                w.set_external_contacts(source.contacts_ptr, 1, source.contact_count_ptr)
                w.step(.005)
            v = velocities(w)[:, 0]
            np.testing.assert_allclose(v, velocities(source)[:, 0] if count else [1., -.5], atol=1e-5)

    def test_joint_routing(self):
        for method in ("default", "dvi", "pgs"):
            w = world()
            sphere = w.register_sphere_shape(.1)
            for i in range(3):
                w.add_body(1., [.199*i if i < 2 else .6, 0, 0], shape=sphere,
                           linear_velocity=[float(i == 0), 0, 0], friction=0.)
            uid = w.create_point2point_constraint(1, 2, [.2005, 0, 0], [-.2005, 0, 0])
            if method != "default":
                w.set_joint_solver(uid, method)
            w.set_joint_coupling_iterations(6)
            w.finalize()
            w.step(.005)
            v = velocities(w)[:, 0]
            self.assertGreater(v[2], .05, method)
            self.assertAlmostEqual(v.sum(), 1., places=4, msg=method)
            self.assertLess(abs(v[1] - v[2]), .003, method)

    def test_settings_and_switch(self):
        w = impact()
        for args in (dict(iterations=0), dict(cg_iterations=-1), dict(rest_offset=-.1), dict(tolerance=float("nan")),
                     dict(solimp=[.9, .1, .1, .5, 2]), dict(solref=[-.1, 1])):
            with self.assertRaises(ValueError):
                w.set_primal_newton(**args)
        for name in ("pgs", "dvi", "primal_newton"):
            w.set_solver(name)
            self.assertEqual(w.get_solver(), name)
        w.set_primal_newton(solref=[-1000., -20.], solimp=[.8, .8, .001, .5, 2])
        w.step(.005)
        impulse = .8 / 1.5 * .005 * (1.5 * 20 / .8 + .001 * 1000 / .8)
        np.testing.assert_allclose(velocities(w)[:, 0], [1 - impulse, -.5 + impulse / 2], atol=3e-6)


if __name__ == "__main__":
    unittest.main()
