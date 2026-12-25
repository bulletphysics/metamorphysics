# Stock components first, then specialize

See the [MimicKit Rosetta Stone](../../../recipes/mimickit.md) for setup, reproduction
commands, time accounting and a separate AMP experiment. The research checkout is
external. Training times here exclude setup, compilation and periodic evaluation.
The sample count matches across runs, while the optimizer and update counts differ.

Read this before writing a physics kernel. It has the measurements and the dead ends of one port, so you do not need to repeat
them. The task is MimicKit's humanoid spin kick: 34 dofs, 464 observations, 262 M samples in 2,000 iterations, on one RTX 5090.

| | Training | Rollout | Learning | Return in unmodified MimicKit |
|---|---|---|---|---|
| Original (Newton 1.10 / MuJoCo-Warp + PyTorch) | 703.9 s | | | 265.9 |
| **Stock parts** (`MMP_MimicKit/train_stock.py`) | **38.3 s (18×)** | 25.9 s | 12.5 s | 267.4 (three seeds: 266.5–267.4) |
| **Specialized** (`MMP_MimicKit/mimic_rl.py`, `src/`) | **22.9 s (31×)** | 11.3 s | 11.6 s | 267.3 |

Both use the same schedule, samples and final [1024, 512] policy. The stock physics has no self-collisions; the specialized one
has them in the last 300 iterations.

## A separate training stage
In this experiment the original framework keeps its task,
rewards, logging and evaluation. MMP trains the policy in a graph of its own and hands back a checkpoint.

One training iteration of the original takes 346 ms: 166 ms physics, 145 ms learning, 36 ms policy and PyTorch task code.

| What MMP replaces | Iteration | Speedup |
|---|---|---|
| Physics only (37 ms at 4,096 worlds × 32 steps) | 218 ms | 1.6× (calculated from the measured parts) |
| Learner only (19 ms) | 221 ms | 1.6× (calculated) |
| Both, with the task still in PyTorch | 92 ms | 4× (calculated) |
| **The whole iteration, as a separate stage** | 19 ms | **18× (measured)** |

The framework's part of an iteration also grows with shorter rollouts of more worlds, which is where MMP gains most.
MimicKit can continue training from the checkpoint with its own simulator and optimizer (`MMP_MimicKit/tools/finetune_mimickit.py`).

## The Recipe
1. **Build the stock version first.** It takes one Python file and one task kernel file. It proves the task code, gives a
   policy to test, and is the reference for every later kernel.
   - Physics: `CoopKernel(model.from_mujoco(m), engine="limbs", fast_math=True)`
   - Learner: `mmp_ppo` with BF16, `ordered_minibatches=DIRECT`, a small network, and `continue_from` for the final one
   - Copy `MMP_MimicKit/train_stock.py` and `src/stock_task.cu`, and replace the task.
2. **Measure the parts** (`MMP_MimicKit/tests/stock_parts.py`): policy, physics, task, learning, each as its own graph.
3. **Specialize only if it pays.** An agent-made kernel for one robot gained another 1.7× here. That is worth it for a task
   that will be trained many times. For a few runs, or while the reward still changes, stop at the stock version.
4. If you specialize, start from `src/newton/limb_kernel.h` in TDS. Do not start from an empty file or from `newton_kernel.h`.

Time per iteration of 16,384 worlds × 8 steps × 8 substeps:

| Part | Stock | Specialized |
|---|---|---|
| Physics and task, foot contacts only (iterations 1–1700) | 9.5 ms | 3.6 ms |
| Physics and task, all contacts (1701–2000) | 15.7 ms, no self-collisions | 26.3 ms, with self-collisions |
| Learning, [256, 128] | 3.9 ms | 3.4 ms |
| Learning, [1024, 512] | 18.9 ms | 18.8 ms |

**So look at the physics of the long early stage.** The learner has little left to gain by hand.

## What Made the Physics Fast
Time per substep of a world, and distance of the velocities to MuJoCo after one substep:

| Engine | Time | Median | 99 % |
|---|---|---|---|
| `coop`, general | 103 ns | 2e-5 | 6e-4 |
| `coop`, `engine="limbs"` | 11 ns | 5e-6 | 2e-4 |
| Specialized kernel | 4.1 ns | 2e-5 | 7e-2 |

- **One GPU thread per limb, state in registers.** The trunk is computed by all threads of the world alike, so they only talk
  to add up what the limbs do to it. No shared memory, no barriers.
- **O(n) Newton steps.** A soft contact is a 6×6 stiffness on its body, and a joint limit is armature on its joint. Then
  (M + J'DJ) x = r is one articulated-body pass, without a matrix.
- **Solve for the acceleration correction.** Inverse dynamics gives the residual, one articulated-body pass the
  correction. Together with L D L' instead of cofactors for 3×3 inverses, this removed the bad cases (99 % error 9e-2 → 2e-4)
  and cut the time from 31 to 11 ns.
- **Stop when no row switches.** The cost is quadratic between switches, so a full Newton step is then exact.
- **Worlds in a warp wait for each other.** The mean was 2.7 Newton steps a world and 6.2 a warp of 8 worlds.
- **The specialized kernel goes further** by solving for one foot's 6 accelerations instead of all joints', and by looking for
  self-contacts first: only worlds that have one run the full 128-thread contact solver.
- **Check the stopping tolerance.** In this float32 run, relaxing the tolerance from 1e-8 to 1e-6 reduced the cost from 284 to 113 ns per world substep.

## What Made the Learning Fast
Full runs, each step on top of the previous ones (specialized physics):

| Step | Training |
|---|---|
| Port: 4,096 envs × 32 steps, TF32 | 114.4 s |
| BF16 | 71.9 s |
| 16,384 envs × 8 steps (same samples) | 66.2 s |
| Direct minibatches | 54.4 s |
| Loss kernel for a fixed std | 53.3 s |
| [256, 128] for 1,700 iterations, then grown to [1024, 512] | 22.3 s |
| All contacts and self-collisions for the last 300 | 22.9 s |

Without any curriculum (final network and full contacts throughout) the same code takes 59.2 s and returns 271.5. The schedule
costs about 4 points of return and saves 36 s.

## Do Not Repeat These
- **Minibatches of whole rollout steps** save the gather but learn badly: 227–235 instead of 266. Use `DIRECT`.
- **Fewer updates:** one epoch, or 4 minibatches instead of 8, was faster and clearly worse.
- **Very coarse physics throughout** (4 long substeps, soft approximate feet) ended at 195. Foot contacts must be accurate from the
  start; contacts of other bodies and self-collisions can wait for the last 15 %.
- **A larger network for a better score:** [256, 128], [512, 256] and [1024, 512] scored within a few points of each other.
  Decaying the learning rate over the run mattered more.
- **Changing activation, action bounds or normalizer epsilon "because it should not matter":** the policy must run in the
  original. `mmp_ppo` has ReLU, `bounds_limit` and std + 0.01; MimicKit needs all three as they are.
- **One contact weight per link:** MuJoCo's `invweight0` is per body, and a welded hand has its own.
- **Kernel Factory or CUTLASS tuning while the reward is still changing.** Keep rewards in one small header or as runtime
  parameters, so that a new reward needs no new tuning.

## Tests That Caught Real Errors
- One control step in both environments from the same states (`tests/test_stock_task.py`): the same episode ends and resets,
  rewards equal to 2e-6 in the median.
- One substep against MuJoCo from random poses, bodies on the ground and joints at their limits (`tests/test_stock_physics.py`).
- The final policy in the unmodified original simulator (`tools/eval_mimickit.py`), also when your own simulator says it is fine.
