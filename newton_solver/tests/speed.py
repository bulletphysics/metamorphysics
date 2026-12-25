"""Time of SolverMetamorphysics and SolverMuJoCo for the same motion: robots without control that start on the ground and fall over there
for a second, from the same states, in Warp's graph. "bodies": Newton's joint and body state after every step of 1/60 s; "joints": without the
forward kinematics and without external forces, what a training needs.

  cd newton_solver; PYTHONPATH=.:../bindings/tds python tests/speed.py [ant.usda] [worlds] [cuda:0 or cpu]

On the CPU, Warp runs its kernels, and so SolverMuJoCo, on one thread; SolverMetamorphysics uses one a core (OMP_NUM_THREADS).
"""

import sys
import time

import newton
import numpy as np
import test_solver as T
import warp as wp
from metamorphysics_newton import SolverMetamorphysics
from newton import StateFlags
from newton.solvers import SolverMuJoCo

name, worlds, device = (sys.argv[1:] + ["ant.usda", "4096", "cuda:0"][len(sys.argv) - 1 :])[:3]
worlds = int(worlds)
SUBSTEPS, FRAMES, DT = 4, 60, 1 / 60
model = T.scene(T.ROBOTS[name][1](), worlds, device)
results = {}
for flags, what in ((StateFlags.ALL, "bodies"), (StateFlags.JOINT, "joints")):
    for label in ("SolverMuJoCo", "SolverMetamorphysics"):
        state, control = T.start(model)
        home = [wp.clone(x) for x in (state.joint_q, state.joint_qd)]
        if label == "SolverMuJoCo":
            solver = SolverMuJoCo(model)

            def step():
                for i in range(SUBSTEPS):
                    solver.step(state, state, control, None, DT / SUBSTEPS, state_in_flags=flags if i == 0 else StateFlags.NONE,
                                state_out_flags=flags if i == SUBSTEPS - 1 else StateFlags.NONE)  # fmt: skip
        else:
            solver = SolverMetamorphysics(model, substeps=SUBSTEPS, forces=what == "bodies", fast_math=True)

            def step():
                solver.step(state, state, control, None, DT, state_in_flags=flags, state_out_flags=flags)
        step()
        launch = step
        if device != "cpu":
            with wp.ScopedCapture(device) as capture:
                step()
            launch = lambda graph=capture.graph: wp.capture_launch(graph)  # noqa: E731
        times = []  # of every sixth of the second
        for _ in range(3 if device == "cpu" else 5):
            solver.reset(state, flags=StateFlags.NONE)
            wp.copy(state.joint_q, home[0])
            wp.copy(state.joint_qd, home[1])
            wp.synchronize()
            at = [time.perf_counter()]
            for frame in range(FRAMES):
                launch()
                if frame % 10 == 9:
                    wp.synchronize()
                    at.append(time.perf_counter())
            times.append(np.diff(at) / 10)
        parts = np.median(times, axis=0)
        results[label, what] = parts.mean()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        height = state.body_q.numpy().reshape(worlds, -1, 7)[:, 0, 2].mean()
        if label == "SolverMuJoCo":
            label += f" ({solver.mjw_data.nacon.numpy()[0] / worlds:.1f} contacts a world at the end)"
        print(f"{name}, {worlds} worlds, {device}, {what}: {label} {1e3 * results[label.split()[0], what]:.3f} ms a step of {SUBSTEPS} substeps, "
              f"{1e9 * results[label.split()[0], what] / SUBSTEPS / worlds:.2f} ns a substep of a world "
              f"({' '.join(f'{1e9 * t / SUBSTEPS / worlds:.1f}' for t in parts)} along the second); the trunk is at {height:.4f} m at the end", flush=True)  # fmt: skip
    print(f"  {results['SolverMuJoCo', what] / results['SolverMetamorphysics', what]:.1f} times faster")
