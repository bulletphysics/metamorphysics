# Metamorphysics RL recipes and Rosetta Stones

**Bring a task you already know how to score.** A Rosetta Stone follows that
task from its original simulator through a different training implementation
and back to the original evaluator. A useful first milestone is one matching
transition. The next is a policy that the original trainer can load.

> Read [mmp-fast-rl](../skills/mmp-fast-rl/SKILL.md) and choose the closest
> task below. Find the source of its reset, physics, controller, observation,
> reward and termination logic. Trace one control step on recorded inputs.
> Propose the smallest port and a test that would catch a wrong result.
> Keep the original evaluator available for comparison.

[Python Quickstart Guide](../docs/metamorphysics_quickstart_guide.md) ·
[Bullet 4 Quickstart Guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md) ·
[Agent prompts](../skills/prompts/researcher_prompts.md) ·
[Python PPO](../mmp_ppo/README.md) ·
[Native CUDA samples](https://github.com/bulletphysics/bullet4/tree/main/examples/cpp_rl)

## Choose an experiment

Try the [accelerated projects](../docs/metamorphysics_quickstart_guide.md#try-the-accelerated-projects)
for humanoid motion imitation in MimicKit and UR7e nut threading in UW Lab.

**Try CartPole without external task data.** The
[Python policy exercise](../docs/metamorphysics_quickstart_guide.md#train-and-run-a-policy)
starts with a known target. The [Bullet 4 trainer](https://github.com/bulletphysics/bullet4/blob/main/examples/cpp_rl/train_cartpole_bullet4.cu)
balances a pole with native CUDA dynamics and PPO. To watch updates in a
browser, run the [WebGPU version](../examples/webgpu_rl/index.html).

```bash
python -m http.server 8000 --directory examples/webgpu_rl
```

Open `http://localhost:8000/` and change gravity during training. Look at both
return and episode length. The WGSL version runs rollout, advantage estimation,
PPO and Adam on WebGPU, with a JavaScript fallback.

**Port a robot task.** The named research projects in this table are separate
checkouts. The links lead to recipes, demos or sample code you can inspect here
or in Bullet 4. A web demo can play a policy without containing its training data.

| Task and source | What to reuse | How to check it |
|---|---|---|
| [MimicKit spin kick and AMP location](mimickit.md) · `MMP_MimicKit` | Cooperative Newton with `engine="limbs"`, direct minibatches, growing networks and an optional adversarial motion prior | Evaluate in MimicKit, continue training there and compare motion style as well as return |
| Go2 WalkStand · `go2_walkstand_mmp` · Isaac Lab and Newton | Baked PGS dynamics, then a short primal Newton stage | Compare resting foot heights, accelerations at the **control** rate and standing motion in Isaac Lab |
| [MicroDuck](../docs/microduck/index.html) and Unitree G1 · `microduck_rl`, `mjlab_tds` · mjLab | Model servo response, expose mass and inertia inputs for randomization, progress from simple foot geometry to hulls and Newton | Test fixed commands and randomized walking separately. Count falls and leg crossings |
| [Wuji Hand 2](../docs/wuji/preview.html) · `Wuji-Hand2-Metamorphysics` · Isaac Lab and PhysX | Bake contact slots, generate hull contacts in CUDA, vary the number of manifold points | Check both cube reorientations and drops under the original contact model |
| Rizon 4s and Sharpa Wave · `MMP_Dex` · NVIDIA Dex | Grow the recurrent policy, add stereo inputs and reduce teacher assistance | Cross-check actor outputs at handoff, audit peg penetration and separate assisted from randomized trials |
| ViSiR-Parkour · `mmp_visir_parkour` | Batched camera rays, PPO and teacher demonstrations | Count bypassed obstacles and failed traversals as well as completion time |

The [MimicKit example](mimickit.md) makes the tradeoff concrete. Stock parts
trained the spin kick in 38.3 s on one RTX 5090. Specializing for that robot
reduced training time to 22.9 s. The source simulator gave the two exported
policies nearly the same score. The AMP task shows why a single score can miss
a change in the motion.

## A recipe for your own task

1. **Record a baseline.** Run `python -m metamorphysics.cli --describe --json`.
   Save source revisions, device, model, timestep, policy interval, seeds,
   environment count and a reference rollout. Record initialization, simulation,
   learning and evaluation time separately.
2. **Replay the inputs.** Adapt the [parity probe](../skills/mmp-fast-rl/scripts/parity_probe_template.py).
   Compare zero actions and the same seeded actions. Check the first differing
   state, then controller targets, contacts, observations, rewards and resets.
3. **Train with stock components.** Use the [solver selection guide](../skills/mmp-fast-rl/references/02_tds_bake_guide.md)
   and [PPO buffer contract](../mmp_ppo/README.md). Compare eager execution with
   graph replay from the same state. Adapt the [timing template](../skills/mmp-fast-rl/scripts/bench_graph_template.py)
   before specializing a kernel.
4. **Change one thing at a time.** A physics curriculum changes geometry, contacts
   or solvers. A network curriculum changes model capacity. An environment
   curriculum changes what the robot encounters. Compare each [schedule](../skills/mmp-fast-rl/references/06_curriculum_design.md)
   to its simplest and final settings held constant, at equal samples and again
   at equal wall time.
5. **Return to the source simulator.** Restore weights and normalizers, test
   action agreement and score the exported policy with the original evaluator.
   Report seed variation, failure counts and any changes in training assumptions.
   Sim-to-sim agreement is one step toward [testing predictions against measurements](../docs/metamorphysics_quickstart_guide.md#compare-a-prediction-with-a-measurement).

See [the verification checklist](../skills/mmp-fast-rl/references/07_gotchas_and_verification.md)
and [Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](https://arxiv.org/abs/2612.29337) for the experiments and their limits.
