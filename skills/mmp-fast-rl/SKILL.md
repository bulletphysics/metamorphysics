---
name: mmp-fast-rl
description: Port or accelerate a robotics reinforcement learning task with Bullet 4, Metamorphysics, TDS and PPO. Test simulator parity and policy transfer, profile CUDA graph execution and measure physics, network and environment curricula.
---

# Bullet 4 & Metamorphysics (`mmp-fast-rl`) Porting & Curriculum Playbook

Use this skill when porting an existing robotics RL task to **Bullet 4 / Metamorphysics (MMP) + TDS + `mmp_ppo`** or accelerating an existing port using **single-CUDA-graph execution** and **3-axis curricula** (Physics, Neural Network, Environment).

## Start with a reproducible experiment

Ask for the original task, its launch command, evaluation method and available
checkpoint if the project doesn't already supply them. Use the
[Rosetta Stones](../../recipes/README.md) and
[starter prompts](../prompts/researcher_prompts.md) to choose a reference.
The [MimicKit port](../../recipes/mimickit.md) demonstrates training a policy
and returning it to the source simulator for scoring and further training.

For a floating articulated robot on flat ground, try the
[stock components](references/08_stock_first_then_specialize.md) first.
Build a separate training stage when practical. Keep the original evaluator
and measure where time goes before specializing for one robot. Prefer the
user's requested integration when a separate stage would change their workflow.

## Locate the implementation

- **Bullet 4** owns the C++/CUDA physics core, native CPU and CUDA PPO training
  and inference in `extras/mmp_ppo`, visualizers and
  [native CUDA samples](https://github.com/bulletphysics/bullet4/tree/main/examples/cpp_rl).
- **TDS** owns articulated dynamics, native kernel generation and cooperative
  Newton kernels. The Python interface is `metamorphysics.tds_bake`.
- **Metamorphysics** supplies Python bindings, `metamorphysics.ppo`, the
  [CUDA fallback and checkpoint tools](../../mmp_ppo/README.md), and this skill.

Read [AGENTS.md](../../AGENTS.md) and the instructions for any sibling project
you edit. Check the installation first, then the optional components your task
uses. The [Python guide](../../docs/metamorphysics_quickstart_guide.md) and
[Bullet 4 guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md)
cover the build options.

```bash
python -m metamorphysics.cli --describe --json
python -m metamorphysics.tds_bake schema
python -c "from metamorphysics import ppo; print(ppo.__file__); print(ppo.build())"
```

## 7-Stage Porting & Optimization Workflow

Execute these stages **in order**. Do not skip a verification gate.

### Stage 1 — Measure the source environment
Read `references/01_audit_checklist.md`. Inspect the actual source code and compiled physics state of the original framework (Isaac Lab / mjLab / Dex) and write `docs/task_spec.md` documenting:
- Exact physics `dt`, substeps, solver type/iterations, `solref`/`refsafe`, friction combine rules, and active colliders.
- Actuator law (implicit PD vs. explicit DCMotor torque-speed clamp vs. BAM servo voltage/lag/backlash).
- Exact observation, reward, contact-sensor, and `joint_acc` evaluation cadence (e.g., 20 ms vs. 5 ms).
- Full DR distributions, episode termination/truncation rules, curriculum triggers, and exact PPO hyperparameters (`std_mode`, `obs_norm_mode`, network widths, clipping, LR schedule).

### Stage 2 — Extract Robot Model & Bake Physics (`*_model.py`, `*_tds.py`)
Read `references/02_tds_bake_guide.md`. Pick the right physics backend(s):
- **`tds_bake` PGS**: Try for early training (sphere/capsule feet, baked articulated dynamics + `inertia_inputs` DR).
- **`tds_bake.coop`, `engine="limbs"`** — Try it first for a supported floating robot on a plane. The MimicKit humanoid measured about 11 ns per world substep on an RTX 5090.
- **`tds_bake.coop`, general engine** — Check the importer for supported hinge, slide and ball joint models when the limb solver rejects a model.
- **Contact slots + custom `k_collide` (`*_task.cu`)**: Dexterous manipulation with custom convex-hull SAT narrowphase + self-collision penalty torques (Wuji Hand 2 pattern).
- **`solver="external"`**: Couple `tds_bake` articulation factorization with Bullet 4 or another contact solver.

### Stage 3 — Physics Parity Probe Gate (Mandatory Before Porting PPO)
Read `references/03_parity_probes.md` and adapt `scripts/parity_probe_template.py`.
Run **0-action free-fall** and **seeded N(0,1) action** rollouts in both the original simulator and your MMP/TDS world. Compare base pose, joint angles, contact forces, and `joint_acc²` step-by-step. **Do not proceed to PPO until parity mismatches are diagnosed and resolved.**

### Stage 4 — Port Task Logic to CUDA (`*_task.cu`)
Read `references/04_task_cuda_patterns.md`. Implement the entire MDP on device buffers with zero host copies:
- `k_pre` (action clip/scale/EMA/soft-limits), `k_collide` (if custom narrowphase), `k_substep` (actuators, gravity, self-collision penalty torques), `k_post1` (rewards, terminations, metrics), `k_cur` (curricula), `k_post2` (resets, commands, disturbances, noisy observations).
- Reduce TensorBoard scalars on GPU; copy to host only every 10–50 iterations.

### Stage 5 — Single-CUDA-Graph Integration with `mmp_ppo`
Read `references/05_cuda_graph_rules.md`.
- Wire `mmp_ppo` directly onto your device buffers (`obs`, `rewards`, `dones`, `time_outs`, `actions`) — either via Python (`from metamorphysics import ppo`, `ppo.MMPPPO`) or C++/CUDA (`mmp_ppo.h`, `mmp::Ppo`).
- Run **1 eager warmup iteration** (autotunes cuBLASLt/CUTLASS plans), then capture the entire iteration (`begin_iter` → rollout loop → `returns` → `update`) into **one CUDA graph**.
- Verify eager vs. captured-graph equivalence and adapt `scripts/bench_graph_template.py` to separate collection vs. learning time.

### Stage 6 — Design & Gate 3-Axis Curricula ("Metamorphysics")
Read `references/06_curriculum_design.md`. Measure each axis separately while preserving weights, Adam moments, normalizers, and curriculum counters:
1. **Physics Curriculum:** Coarse PGS / sphere contacts / no self-collision forces → convex hulls / self-collision forces → short `tds_bake.coop` primal Newton tail (or gravity/DR ramp). Recapture CUDA graph cleanly on handoff.
2. **Neural Network Curriculum:** Small MLP (BF16) → wider MLP with the same outputs (`MMPPPO.continue_from`), or → function-preserving LSTM width growth (`256 → 512 → 1024` via `mmp_ppo.curriculum`), Stage B critic-only warmup (`critic_warmup_iters`, asserting bitwise actor preservation), or privileged → stereo/depth modality graft (`graft_obs_weights` + MSE/Huber imitation).
3. **Environment Curriculum:** Gated ADR / goal progression / planner or teacher guidance fade (`85% → 0%`), retrying if a held-out gate fails.

### Stage 7 — Verify the exported policy
Read `references/07_gotchas_and_verification.md`. Report the following checks for the features in use.
1. **Unit tests:** `mmp_ppo` parity vs. reference, network-growth exact output preservation, bitwise actor freeze during critic warmup.
2. **Checkpoint & ONNX parity:** Load the checkpoint in the original framework. Where supported, verify ONNX with the baked normalizer against the same reference inputs.
3. **Source evaluation** — Score the final policy inside the **unmodified original simulator** (Isaac Lab / mjLab / CPU MuJoCo) + mesh/contact penetration audits. Never report simplified-stage training metrics as final transfer results.
4. **3-Arm Curriculum Ablation:** Whenever using a physics or network curriculum, compare *Curriculum* vs. *Fast-only throughout* vs. *Final-fidelity throughout* at matched sample counts and again at matched wall-clock time. Record optimizer updates separately.

## Reference ports

The [task index](../../recipes/README.md) covers Go2, MicroDuck, G1, Wuji Hand 2,
Dex, ViSiR-Parkour and browser CartPole. See [MimicKit](../../recipes/mimickit.md)
for the spin kick and for the AMP location task, where a higher return initially
came with a lower style score. Treat measured speedups as results for specific
tasks, budgets and hardware. Report any test you could not run.
