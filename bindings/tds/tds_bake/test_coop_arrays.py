"""Checks that the coop engines take the arrays of every library, on the CPU and on a GPU, and without PyTorch; with a robot that has
two joints on a body, and with forces from outside.

  cd bindings/tds; python -m tds_bake.test_coop_arrays      (needs mujoco; tests PyTorch and Warp if they are there)
"""

import os
import subprocess
import sys
import tempfile
import unittest

import mujoco
import numpy as np

from .coop import limbs, runtime
from .coop import model as coop_model

def _row_major(x):
    return np.array(x, np.float32, order="C")


LIBRARIES = {"numpy": (_row_major, np.array, "cpu")}  # make an array, read it, the device
try:
    import torch

    LIBRARIES["torch, CPU"] = (lambda x: torch.tensor(_row_major(x)), lambda x: x.numpy(), "cpu")
    if torch.cuda.is_available():
        LIBRARIES["torch"] = (lambda x: torch.tensor(_row_major(x), device="cuda"), lambda x: x.cpu().numpy(), 0)
except ImportError:
    pass
try:
    import warp as wp

    wp.config.quiet = True
    LIBRARIES["warp, CPU"] = (lambda x: wp.array(_row_major(x), device="cpu"), lambda x: x.numpy(), "cpu")
    if wp.is_cuda_available():
        LIBRARIES["warp"] = (lambda x: wp.array(_row_major(x), device="cuda:0"), lambda x: x.numpy(), 0)
except ImportError:
    pass

LEG = """<body pos="{x} {y} 0"> <joint name="yaw{i}" axis="0 0 1" pos="-0.1 0 0"/> <joint name="hip{i}" axis="{y} {m} 0" range="-1 1" limited="true"/> <geom type="capsule" fromto="0 0 0 {x} {y} 0" size="0.05"/>
  <body pos="{x} {y} 0"> <joint name="knee{i}" axis="{y} {m} 0"/> <geom type="capsule" fromto="0 0 0 {x} {y} -0.3" size="0.04"/> </body></body>"""


def walker():
    legs = [LEG.format(i=i, x=x, y=y, m=-x) for i, (x, y) in enumerate(((0.3, 0.3), (-0.3, 0.3), (-0.3, -0.3), (0.3, -0.3)))]
    drives = "".join(f'<position joint="{j}{i}" kp="40" kv="2"/>' for i in range(4) for j in ("yaw", "hip", "knee"))
    return mujoco.MjModel.from_xml_string(f"""<mujoco> <option timestep="0.004" integrator="implicitfast"/>
      <default><geom contype="1" conaffinity="0"/><joint armature="0.01"/></default>
      <worldbody> <geom type="plane" size="5 5 1" contype="0" conaffinity="1"/>
        <body pos="0 0 0.4"> <freejoint/> <geom type="sphere" size="0.2"/> {"".join(legs)} </body></worldbody>
      <actuator>{drives}</actuator></mujoco>""")


N, STEPS = 100, 50
MODEL = walker()
rng = np.random.default_rng(0)
Q, V, U = np.tile(MODEL.qpos0[:, None], N), rng.normal(0, 0.3, (MODEL.nv, N)), rng.uniform(-0.5, 0.5, (MODEL.nu, N))


def drop(engine, library, **options):
    """The heights after the walkers have landed."""
    array, numpy, device = LIBRARIES[library]
    kernel = runtime.CoopKernel(coop_model.from_mujoco(MODEL), engine=engine, device=device, **options)
    q, v, ws, u = array(Q), array(V), array(0 * V), array(U)
    kernel.step(q, v, ws, u, substeps=STEPS)
    return numpy(q)


class CoopArraysTest(unittest.TestCase):

    def test_libraries_agree(self):
        d = mujoco.MjData(MODEL)
        d.qpos[:], d.qvel[:], d.ctrl[:] = Q[:, 0], V[:, 0], U[:, 0]
        for _ in range(STEPS):
            mujoco.mj_step(MODEL, d)
        self.assertGreater(d.ncon, 0)
        for engine in ("general", "limbs"):
            reference = drop(engine, "numpy")
            self.assertLess(np.abs(reference[:, 0] - d.qpos).max(), 2e-3)
            for library in LIBRARIES:
                with self.subTest(engine=engine, library=library):
                    error = np.abs(drop(engine, library) - reference).max(0)
                    print(f"  {engine}, {library}: after {STEPS} steps, against numpy: median {np.median(error):.1e}, max {error.max():.1e}")
                    self.assertLess(np.median(error), 1e-4)

    def test_forces(self):
        """Forces on the dofs, against MuJoCo's qfrc_applied: median and largest difference of the positions, against their effect."""
        force = np.random.default_rng(1).normal(0, 1, (MODEL.nv, N)) * np.where(np.arange(MODEL.nv) < 6, 60, 3)[:, None]
        d, reference = mujoco.MjData(MODEL), np.zeros_like(Q)
        for i in range(N):
            mujoco.mj_resetData(MODEL, d)
            d.qpos[:], d.qvel[:], d.ctrl[:], d.qfrc_applied[:] = Q[:, i], V[:, i], U[:, i], force[:, i]
            for _ in range(STEPS):
                mujoco.mj_step(MODEL, d)
            reference[:, i] = d.qpos
        for engine in ("general", "limbs"):
            for library, (array, numpy, device) in LIBRARIES.items():
                with self.subTest(engine=engine, library=library):
                    kernel = runtime.CoopKernel(coop_model.from_mujoco(MODEL), engine=engine, device=device, forces=True)
                    q, v, ws, u = array(Q), array(V), array(0 * V), array(U)
                    kernel.step(q, v, ws, u, substeps=STEPS, force=array(force))
                    error, effect = (np.abs(numpy(q) - x).max(0) for x in (reference, drop(engine, library)))
                    print(f"  {engine}, {library}: median {np.median(error):.1e}, max {error.max():.1e}; the forces' effect {np.median(effect):.1e}")
                    self.assertLess(np.median(error), 1e-4)
                    self.assertGreater(np.median(effect), 0.1)
                    q = array(Q)
                    kernel.step(q, array(V), array(0 * V), u, substeps=STEPS)
                    self.assertLess(np.median(np.abs(numpy(q) - drop(engine, library))), 1e-4)
        with self.assertRaisesRegex(ValueError, "forces=True"):
            runtime.CoopKernel(coop_model.from_mujoco(MODEL), device="cpu").step(_row_major(Q), _row_major(V), None, _row_major(U), force=_row_major(V))

    def test_out_and_padded_rows(self):
        """Writes elsewhere, in a part of a wider array, and leaves the inputs and the rest alone."""
        for library, (array, numpy, device) in LIBRARIES.items():
            with self.subTest(library=library):
                kernel = runtime.CoopKernel(coop_model.from_mujoco(MODEL), engine="limbs", device=device)
                wide = [array(np.pad(x, ((0, 0), (0, 28)), constant_values=7)) for x in (Q, V, 0 * V, U)]
                out, stats = [array(np.full(x.shape, 7)) for x in wide[:3]], array(np.zeros((16, N + 28)))
                kernel.step(*(x[:, :N] for x in wide), substeps=STEPS, out=[x[:, :N] for x in out], stats=stats[:, :N], fric=array(np.ones(N)))
                self.assertTrue((numpy(wide[0])[:, :N] == np.float32(Q)).all())
                self.assertTrue(all((numpy(x)[:, N:] == 7).all() for x in out))
                self.assertLess(np.median(np.abs(numpy(out[0])[:, :N] - drop("limbs", library))), 1e-4)
                self.assertTrue((numpy(stats)[4, :N] >= STEPS).any())

    def test_refusals(self):
        for library, (array, _, device) in LIBRARIES.items():
            kernel = runtime.CoopKernel(coop_model.from_mujoco(MODEL), engine="limbs", device=device)
            q, v, ws, u = array(Q), array(V), array(0 * V), array(U)
            other = next((x for x in LIBRARIES if (LIBRARIES[x][2] == "cpu") != (device == "cpu")), None)
            wrong = [(ValueError, "qpos", (v, v, ws, u)), (ValueError, "ctrl", (q, v, ws, u[:3])), (ValueError, "qvel", (q, v[:, :5], ws, u)),
                     (ValueError, "transposed", (array(Q.T).T if library.startswith(("numpy", "torch")) else array(Q.T).transpose(), v, ws, u)),
                     (ValueError, "apart", (q, array(np.pad(V, ((0, 0), (0, 3))))[:, :N], ws, u)), (TypeError, "qpos", (Q.tolist(), v, ws, u))]
            if other:
                wrong.append((TypeError, "array", (LIBRARIES[other][0](Q), v, ws, u)))
            if library == "numpy":
                fixed = q.copy()
                fixed.flags.writeable = False
                wrong += [(TypeError, "float32", (Q, v, ws, u)), (ValueError, "read-only", (fixed, v, ws, u))]
            for error, words, args in wrong:
                with self.subTest(library=library, words=words), self.assertRaisesRegex(error, words):
                    kernel.step(*args)
            with self.subTest(library=library), self.assertRaisesRegex(ValueError, "stats"):
                kernel.step(q, v, ws, u, stats=array(np.zeros((8, N))))

    @unittest.skipUnless("warp" in LIBRARIES, "Warp on a GPU")
    def test_in_a_warp_graph(self):
        kernel = runtime.CoopKernel(coop_model.from_mujoco(MODEL), engine="limbs")
        q, v, ws, u = (LIBRARIES["warp"][0](x) for x in (Q, V, 0 * V, U))
        with wp.ScopedCapture("cuda:0") as capture:
            kernel.step(q, v, ws, u, substeps=STEPS // 10)
        self.assertTrue((q.numpy() == np.float32(Q)).all())  # recorded, not run
        for _ in range(10):
            wp.capture_launch(capture.graph)
        self.assertLess(np.median(np.abs(q.numpy() - drop("limbs", "warp"))), 1e-4)

    def test_without_torch(self):
        """The CPU and Warp, in a process that cannot import PyTorch."""
        package = __package__
        code = f"""
import sys; sys.modules["torch"] = None
from {package} import test_coop_arrays as t
assert not any(x.startswith("torch") for x in t.LIBRARIES)
for library in t.LIBRARIES: print("  without torch,", library, t.drop("limbs", library)[2, :3])
"""
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * package.count("."), ".."))
        run = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env={**os.environ, "PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")])}, capture_output=True, text=True)
        print(run.stdout, end="")
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_in_a_cpp_program(self):
        """The generated file in a C++ program, under two names: no Python, no CUDA."""
        source = limbs.source(coop_model.from_mujoco(MODEL), lanes=1)
        main = f"""#include <cstdio>
extern "C" void walker_step(int n, int stride, const float* qpos, const float* qvel, const float* ws, const float* ctrl, const float* fric,
                            float* qpos_out, float* qvel_out, float* ws_out, int substeps, float* stats, const float* force);
int main() {{
  float q[] = {{{", ".join(map(str, Q[:, 0]))}}}, v[{MODEL.nv}] = {{{", ".join(map(str, V[:, 0]))}}}, u[] = {{{", ".join(map(str, U[:, 0]))}}};
  walker_step(1, 1, q, v, nullptr, u, nullptr, q, v, nullptr, {STEPS}, nullptr, nullptr);
  for (float x : q) printf("%.7g ", x);
}}"""
        with tempfile.TemporaryDirectory() as folder:
            at = lambda name: os.path.join(folder, name)  # noqa: E731
            for name, text in (("walker.cpp", source), ("main.cpp", main)):
                with open(at(name), "w") as f:
                    f.write(text)
            cxx = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-Wall", "-Wno-unknown-pragmas"]
            for name in ("walker", "other"):  # the names of a second robot must not get mixed up with the first's
                run = subprocess.run([*cxx, f"-DCOOP_STEP={name}_step", "-c", at("walker.cpp"), "-o", at(name + ".o")], capture_output=True, text=True)
                self.assertEqual((run.returncode, run.stderr), (0, ""))
            subprocess.run([*cxx, at("main.cpp"), at("walker.o"), at("other.o"), "-o", at("main")], check=True)
            result = np.array(subprocess.run([at("main")], capture_output=True, text=True, check=True).stdout.split(), float)
        self.assertLess(np.abs(result - drop("limbs", "numpy")[:, 0]).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
