"""Newton's ant learns to run: Newton's USD importer, state and control, a task in Warp, a Newton solver, and Metamorphysics' PPO.
A training iteration is one CUDA graph. No PyTorch. The solver is one line: compare --solver metamorphysics with --solver mujoco.

  cd newton_solver; PYTHONPATH=.:../bindings/tds:../mmp_ppo/python python examples/train_ant.py [--solver mujoco] [--iterations 300]
"""

import argparse
import os
import time

import mmp_ppo
import newton
import numpy as np
import warp as wp
from metamorphysics_newton import SolverMetamorphysics
from newton import StateFlags

parser = argparse.ArgumentParser()
parser.add_argument("--solver", choices=("metamorphysics", "mujoco"), default="metamorphysics")
parser.add_argument("--iterations", type=int, default=300)
args = parser.parse_args()

WORLDS, STEPS, SUBSTEPS, DT, EPISODE = 4096, 24, 4, 1 / 60, 300
COORDS, DOFS, JOINTS = 15, 14, 8
OBS = 13 + 3 * JOINTS


# ---------------------------------------------------------------- the task
@wp.func
def reward(forward: float, upright: float, effort: float):
    return wp.min(forward, 4.0) + 0.5 * upright - 0.01 * effort


@wp.kernel
def act(action: wp.array2d[float], rest: wp.array[float], target: wp.array[float]):
    w, j = wp.tid()
    target[w * COORDS + 7 + j] = rest[7 + j] + 0.5 * wp.clamp(action[w, j], -3.0, 3.0)


@wp.kernel
def judge(joint_q: wp.array[float], joint_qd: wp.array[float], action: wp.array2d[float], age: wp.array[int], rewards: wp.array[float],
          dones: wp.array[wp.uint8], timeouts: wp.array[wp.uint8], over: wp.array[wp.bool]):  # fmt: skip
    w = wp.tid()
    q, v = w * COORDS, w * DOFS
    up = wp.quat_rotate_inv(wp.quat(joint_q[q + 3], joint_q[q + 4], joint_q[q + 5], joint_q[q + 6]), wp.vec3(0.0, 0.0, 1.0))
    effort = float(0.0)
    for j in range(JOINTS):
        effort += action[w, j] * action[w, j]
    rewards[w] = reward(joint_qd[v], up[2], effort)
    age[w] += 1
    fell = joint_q[q + 2] < 0.25 or up[2] < 0.3
    late = age[w] >= EPISODE
    over[w] = fell or late
    dones[w] = wp.uint8(fell or late)
    timeouts[w] = wp.uint8(late and not fell)


@wp.kernel
def begin(over: wp.array[wp.bool], rest: wp.array[float], age: wp.array[int], draws: wp.array[int], joint_q: wp.array[float], joint_qd: wp.array[float]):
    w = wp.tid()
    if not over[w]:
        return
    age[w] = 0
    draws[w] += 1
    rng = wp.rand_init(draws[w], w)
    for k in range(COORDS):
        joint_q[w * COORDS + k] = rest[k] + wp.where(k >= 7, wp.randf(rng, -0.1, 0.1), 0.0)
    for k in range(DOFS):
        joint_qd[w * DOFS + k] = wp.randf(rng, -0.1, 0.1)


@wp.kernel
def look(joint_q: wp.array[float], joint_qd: wp.array[float], action: wp.array2d[float], obs: wp.array2d[float]):
    w = wp.tid()
    q, v = w * COORDS, w * DOFS
    body = wp.quat(joint_q[q + 3], joint_q[q + 4], joint_q[q + 5], joint_q[q + 6])
    up = wp.quat_rotate_inv(body, wp.vec3(0.0, 0.0, 1.0))
    ahead = wp.quat_rotate_inv(body, wp.vec3(1.0, 0.0, 0.0))
    speed = wp.quat_rotate_inv(body, wp.vec3(joint_qd[v], joint_qd[v + 1], joint_qd[v + 2]))
    turn = wp.quat_rotate_inv(body, wp.vec3(joint_qd[v + 3], joint_qd[v + 4], joint_qd[v + 5]))
    obs[w, 0] = joint_q[q + 2]
    for k in range(3):
        obs[w, 1 + k] = up[k]
        obs[w, 4 + k] = ahead[k]
        obs[w, 7 + k] = speed[k]
        obs[w, 10 + k] = turn[k]
    for j in range(JOINTS):
        obs[w, 13 + j] = joint_q[q + 7 + j]
        obs[w, 13 + JOINTS + j] = joint_qd[v + 6 + j]
        obs[w, 13 + 2 * JOINTS + j] = action[w, j]


# ---------------------------------------------------------------- the worlds
ant = newton.ModelBuilder()
newton.solvers.SolverMuJoCo.register_custom_attributes(ant)
ant.add_usd(os.path.join(os.path.dirname(newton.__file__), "examples", "assets", "ant.usda"), enable_self_collisions=False)
scene = newton.ModelBuilder()
scene.replicate(ant, WORLDS)
scene.add_ground_plane()
model = scene.finalize(device="cuda:0")
state, control = model.state(), model.control()
rest = model.joint_target_q.numpy()[:COORDS].copy()  # the drives' targets are a pose that stands
rest[:7] = model.joint_q.numpy()[:7]
rest[2] = 0.6
rest = wp.array(rest, device="cuda:0")

if args.solver == "metamorphysics":
    solver = SolverMetamorphysics(model, substeps=SUBSTEPS, forces=False, fast_math=True)

    def simulate():
        solver.step(state, state, control, None, DT, state_out_flags=StateFlags.JOINT)
else:
    solver = newton.solvers.SolverMuJoCo(model)

    def simulate():
        for i in range(SUBSTEPS):
            solver.step(state, state, control, None, DT / SUBSTEPS, state_in_flags=StateFlags.JOINT if i == 0 else StateFlags.NONE,
                        state_out_flags=StateFlags.JOINT if i == SUBSTEPS - 1 else StateFlags.NONE)  # fmt: skip


# ---------------------------------------------------------------- the training
def zeros(*shape, dtype=float):
    return wp.zeros(shape, dtype=dtype, device="cuda:0")


size = mmp_ppo.dims(OBS, 0, JOINTS)
obs, action, rewards = zeros(WORLDS, size["obs_row"]), zeros(WORLDS, size["act_row"]), zeros(WORLDS)
dones, timeouts, over = zeros(WORLDS, dtype=wp.uint8), zeros(WORLDS, dtype=wp.uint8), zeros(WORLDS + 1, dtype=wp.bool)
age, draws = zeros(WORLDS, dtype=int), zeros(WORLDS, dtype=int)
config = mmp_ppo.Config(num_steps_per_env=STEPS, num_learning_epochs=4, num_mini_batches=4, actor_hidden=(256, 128), critic_hidden=(256, 128),
                        init_std=0.8, entropy_coef=0.002, bf16=True)  # fmt: skip
ppo = mmp_ppo.MMPPPO(WORLDS, OBS, 0, JOINTS, config, 1, *(x.ptr for x in (obs, rewards, dones, timeouts, action)))
stream = wp.get_stream("cuda:0").cuda_stream


def observe():
    solver.reset(state, over, flags=StateFlags.NONE)  # forgets the accelerations of the worlds that begin again
    wp.launch(begin, WORLDS, [over, rest, age, draws, state.joint_q, state.joint_qd], device="cuda:0")
    wp.launch(look, WORLDS, [state.joint_q, state.joint_qd, action, obs], device="cuda:0")


def iteration():
    ppo.begin_iter(stream)
    for t in range(STEPS):
        ppo.act(t, stream)
        wp.launch(act, (WORLDS, JOINTS), [action, rest, control.joint_target_q], device="cuda:0")
        simulate()
        wp.launch(judge, WORLDS, [state.joint_q, state.joint_qd, action, age, rewards, dones, timeouts, over], device="cuda:0")
        observe()
        ppo.process(t, stream)
    ppo.returns(stream)
    ppo.update(stream)


over.fill_(True)
observe()
age.assign(np.random.default_rng(0).integers(0, EPISODE, WORLDS).astype(np.int32))
iteration()  # (loads the kernels, tunes the matrix products)
with wp.ScopedCapture("cuda:0") as capture:
    iteration()
ppo.read()
wall, chunk = 0.0, 50
for i in range(0, args.iterations, chunk):
    begun = time.perf_counter()
    for _ in range(chunk):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    wall += time.perf_counter() - begun
    episodes = ppo.read()[1]
    n, forward = max(episodes["episodes"], 1), state.joint_qd.numpy()[::DOFS].mean()
    print(f"iteration {i + chunk}: {wall:.2f} s, return {episodes['return_sum'] / n:.0f}, length {episodes['length_sum'] / n:.0f} of {EPISODE}, "
          f"forward speed {forward:.2f} m/s", flush=True)  # fmt: skip
print(f"{args.solver}: {args.iterations * STEPS * WORLDS / wall / 1e6:.1f} M steps a second")
