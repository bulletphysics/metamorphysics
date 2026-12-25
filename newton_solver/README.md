# metamorphysics-newton

Metamorphysics as a solver for [Newton Physics](https://github.com/newton-physics/newton). Your model, USD or MJCF import, state,
control and viewer stay Newton's; one line changes:

```python
from metamorphysics_newton import SolverMetamorphysics

solver = SolverMetamorphysics(model, substeps=4)          # was: newton.solvers.SolverMuJoCo(model)
solver.step(state_in, state_out, control, None, dt)       # takes the 4 substeps itself
```

It simulates **many copies of one robot on a ground plane**, with MuJoCo's equations: gains, limits, friction and contact
stiffness mean the same as in `SolverMuJoCo`, and so do the results. The robot is compiled into a CUDA kernel, or into C++ on
Warp's CPU device. Warp is used only to translate between Newton's arrays and the engine's. No PyTorch.

## Run it

From a checkout, in an environment with Newton (1.10) and `cuda-bindings`:

```
cd newton_solver
export PYTHONPATH=.:../bindings/tds:../mmp_ppo/python
python examples/train_ant.py                     # the ant learns to run; --solver mujoco for comparison
python tests/test_solver.py                      # against SolverMuJoCo, on the GPU and the CPU
python tests/speed.py humanoid.usda 4096         # time against SolverMuJoCo; a third argument: cpu
```

A new robot takes a few seconds to compile, once: the kernel is cached.

## What it simulates

- Free joint, then hinges, slides, ball, fixed and D6 joints; limits, armature, damping; position and velocity targets, torques.
- Spheres, capsules and boxes against the ground plane.
- `Control.joint_f` and `State.body_f`.

Everything else raises `NotImplementedError` and says why: robots that differ between worlds, self-collisions (or
`ground_only=True` to leave them out), other objects, closed loops, tendons, joint springs, particles, kinematic bodies.
For those, use one of Newton's solvers.

## Fast use

- `substeps=n` instead of n calls.
- `state_in_flags`, `state_out_flags`, as in `SolverMuJoCo.step`: `StateFlags.JOINT` skips the forward kinematics of the bodies.
- `forces=False` if you never set `joint_f` or `body_f`; `fast_math=True` for training.
- `step` can be captured in a Warp graph, together with your task and `mmp_ppo` (`examples/train_ant.py`).
- `engine="limbs"` insists on the fast engine. `"auto"` takes the general one, with a warning, for a robot that the fast one cannot do.
- `solver.kernel(h)`, `solver.qpos`, `solver.qvel`: the engine itself and its arrays (rows, worlds), without any translation.
- The model is compiled in: after a change, `notify_model_changed` compiles it again, and captured graphs must be captured again.

## Measured

The same motion as `SolverMuJoCo`: from 32 random states, the largest difference in any joint or body coordinate or velocity after
20 steps of 1/240 s is 6e-5 (`ant.usda`, `humanoid.usda`, `nv_ant.xml` and a robot with ball joints; GPU and CPU), and 8e-5 after
10 steps with random forces.

Time of a substep of one world, RTX 5090, 4 substeps a step, robots without control that fall over (`tests/speed.py`). "bodies":
all of Newton's state and forces; "joints": joint state only.

| | worlds | SolverMuJoCo | SolverMetamorphysics | |
|---|---|---|---|---|
| ant, 4 contacts, bodies | 4,096 | 44.3 ns | 5.8 ns | 7.7x |
| ant, joints | 4,096 | 43.7 ns | 3.3 ns | 13x |
| ant, bodies | 16,384 | 27.4 ns | 2.5 ns | 11x |
| ant, joints | 16,384 | 26.8 ns | 1.6 ns | 17x |
| humanoid, 16 contacts, bodies | 4,096 | 71.4 ns | 50.6 ns | 1.4x |
| humanoid, joints | 4,096 | 68.4 ns | 45.6 ns | 1.5x |
| humanoid, bodies | 16,384 | 49.3 ns | 25.7 ns | 1.9x |
| humanoid, joints | 16,384 | 48.1 ns | 23.1 ns | 2.1x |

**A robot with many contacts gains little**: worlds that share a warp wait for the one with the most solver iterations.

Training (`examples/train_ant.py`, 4,096 worlds, 300 iterations, 29.5 M steps): 1.83 s with `SolverMetamorphysics`, 6.48 s with
`SolverMuJoCo`, both to a return of 1,250. Task, PPO and everything else are the same, so the solver's gain is diluted to 3.5x.

On the CPU (32 threads, 256 worlds, all of Newton's state): ant 0.35-0.40 µs a substep of a world, humanoid 0.66 µs; `SolverMuJoCo`
19-20 µs and 30 µs, but Warp runs CPU kernels on one thread. Other work on the same cores can slow single steps a lot.
