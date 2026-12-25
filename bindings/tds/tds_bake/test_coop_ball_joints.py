"""Checks the coop engines' ball joints (actuators, limits, integration) and box contacts against MuJoCo: steps from random
states of a floating torso with two box-footed legs and two arms on ball joints. (Limits of ball joints: the general engine only.)

  cd bindings/tds; python -m tds_bake.test_coop_ball_joints      (needs mujoco; on a GPU with PyTorch or Warp, on the CPU with NumPy)
"""

import itertools
import unittest

import mujoco
import numpy as np

from .coop import model as coop_model
from .coop import runtime
from .test_coop_arrays import LIBRARIES

LEG = """
<body name="{s}_thigh" pos="0 {y} -0.05"> <joint name="{s}_hip" type="ball" armature="0.02" {hip}/>
  <geom type="capsule" fromto="0 0 -0.05 0 0 -0.35" size="0.05" mass="4"/>
  <body name="{s}_shin" pos="0 0 -0.4"> <joint name="{s}_knee" axis="0 1 0" range="0 2.6" limited="true" armature="0.02"/>
    <geom type="capsule" fromto="0 0 -0.05 0 0 -0.33" size="0.04" mass="3"/>
    <body name="{s}_foot" pos="0 0 -0.4"> <joint name="{s}_ankle" type="ball" pos="0 0 0.01" armature="0.01"/>
      <geom type="box" pos="0.045 0 -0.0225" size="0.0885 0.045 0.0275" mass="1"/>
    </body></body></body>"""
ARM = """
<body name="{s}_arm" pos="0 {y} 0.35"> <joint name="{s}_shoulder" type="ball" damping="0.3" armature="0.02"/>
  <geom type="capsule" fromto="0 0 0 0 {e} 0" size="0.04" mass="2"/></body>"""
BALLS = ("left_hip", "right_hip", "left_ankle", "right_ankle", "left_shoulder", "right_shoulder")


def humanoid(hip_limit=""):
    position = '<position joint="{}" kp="{}" kv="{}" gear="{}" forcerange="-{f} {f}"/>'
    drives = [position.format(j, 300, 30, g, f=90) for j in BALLS for g in ("1 0 0", "0 1 0", "0 0 1")]
    drives += [position.format(s + "_knee", 500, 50, "1", f=150) for s in ("left", "right")]
    legs = "".join(LEG.format(s=s, y=y, hip=hip_limit) for s, y in (("left", 0.09), ("right", -0.09)))
    arms = "".join(ARM.format(s=s, y=y, e=e) for s, y, e in (("left", 0.2, 0.3), ("right", -0.2, -0.3)))
    return mujoco.MjModel.from_xml_string(f"""<mujoco> <compiler angle="radian"/>
      <option timestep="0.004" integrator="implicitfast" cone="pyramidal" iterations="100" tolerance="1e-10"/>
      <default><geom contype="1" conaffinity="0" friction="1"/></default>
      <worldbody> <geom type="plane" size="5 5 1" contype="0" conaffinity="1"/>
        <body name="torso" pos="0 0 0.95"> <freejoint/> <geom type="capsule" fromto="0 0 0 0 0 0.35" size="0.12" mass="25"/>
        {legs}{arms}</body></worldbody>
      <actuator>{"".join(drives)}</actuator></mujoco>""")


def lowest(m, d, g):
    """Height of the lowest point of a capsule or box."""
    down, size = np.abs(d.geom_xmat[g].reshape(3, 3)[2]), m.geom_size[g]
    capsule = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
    return d.geom_xpos[g][2] - (size[0] + size[1] * down[2] if capsule else size @ down)


def random_states(m, n, seed, turn):
    """n states: ball joints turned by up to `turn` rad, the lowest point of the robot around the ground."""
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    q, v = np.tile(m.qpos0, (n, 1)), rng.normal(0, 1.0, (n, m.nv))
    for i in range(n):
        for j in range(m.njnt):
            a, t = m.jnt_qposadr[j], m.jnt_type[j]
            if t == mujoco.mjtJoint.mjJNT_HINGE:
                q[i, a] = rng.uniform(-0.1, 1.5)
            else:
                a += 3 * (t == mujoco.mjtJoint.mjJNT_FREE)
                axis = rng.normal(size=3)
                mujoco.mju_axisAngle2Quat(q[i, a:a + 4], axis / np.linalg.norm(axis), rng.uniform(0, turn))
                q[i, a:a + 4] *= rng.choice([-1, 1])  # both quaternions of a rotation
        d.qpos[:] = q[i]
        mujoco.mj_kinematics(m, d)
        q[i, 2] -= min(lowest(m, d, g) for g in range(m.ngeom) if m.geom_bodyid[g] > 0) + rng.uniform(-0.01, 0.03)
    return q, v, rng.uniform(-1, 1, (n, m.nu))


def mujoco_steps(m, q, v, u, steps):
    d = mujoco.MjData(m)
    out_q, out_v, rows = q.copy(), v.copy(), np.zeros(len(q), int)
    for i in range(len(q)):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], u[i]
        for _ in range(steps):
            mujoco.mj_step(m, d)
            rows[i] += d.nefc
        out_q[i], out_v[i] = d.qpos, d.qvel
    return out_q, out_v, rows


def coop_steps(m, q, v, u, steps, engine, library):
    array, numpy, device = LIBRARIES[library]
    kernel = runtime.CoopKernel(coop_model.from_mujoco(m), engine=engine, device=device)
    q, v, u = array(q.T), array(v.T), array(u.T)
    kernel.step(q, v, None, u, substeps=steps)
    return numpy(q).T, numpy(v).T


class CoopBallJointsTest(unittest.TestCase):

    def compare(self, m, turn, steps, tol, seed=0, engines=("general", "limbs")):
        q, v, u = random_states(m, 256, seed, turn)
        q1, v1, rows = mujoco_steps(m, q, v, u, steps)
        self.assertGreater((rows > 0).mean(), 0.5)  # contacts and limits take part
        libraries = [x for x in ("numpy", next((x for x in LIBRARIES if LIBRARIES[x][2] != "cpu"), None)) if x]  # the CPU, a GPU
        for engine, library in itertools.product(engines, libraries):
            with self.subTest(engine=engine, library=library):
                q2, v2 = coop_steps(m, q, v, u, steps, engine, library)
                self.assertTrue(np.isfinite(q2).all() and np.isfinite(v2).all())
                err = np.abs(v2 - v1).max(1) / (1 + np.abs(v1).max(1))
                print(f"  {engine}, {library}, {steps} steps: relative error of qvel median {np.median(err):.1e}, 95 % {np.quantile(err, 0.95):.1e}, max {err.max():.1e}")
                self.assertLess(np.quantile(err, 0.95), tol)
                self.assertLess(np.abs(q2 - q1).max(1)[err < tol].max(), tol)

    def test_actuated(self):
        self.compare(humanoid(), turn=1.5, steps=1, tol=1e-3)

    def test_large_rotations(self):  # the rotation vector jumps at pi
        self.compare(humanoid(), turn=3.1, steps=1, tol=1e-3, seed=1)

    def test_several_steps(self):
        self.compare(humanoid(), turn=0.7, steps=10, tol=2e-2, seed=3)

    def test_limits(self):
        self.compare(humanoid('limited="true" range="0 0.6"'), turn=1.2, steps=1, tol=1e-3, seed=2, engines=("general",))

    def test_limits_several_steps(self):
        self.compare(humanoid('limited="true" range="0 0.8"'), turn=0.7, steps=10, tol=2e-2, seed=3, engines=("general",))


if __name__ == "__main__":
    unittest.main()
