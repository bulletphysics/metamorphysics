# Stage 6: 3-Axis Curriculum Engineering ("Metamorphysics")

A curriculum changes physics, network capacity or task difficulty during training.
Measure each schedule against the initial and final configurations held constant.
The [MimicKit recipe](../../../recipes/mimickit.md) shows how to measure transfer and
how to spot a tradeoff between task reward and motion style.

## 3-Axis Decision Matrix

| Axis | Fast / Easy Early Stage | High-Fidelity Final Stage | When to Use | Worked Reference |
|---|---|---|---|---|
| **Physics** | Sphere/capsule contacts, 10-sweep PGS, `self_collision=0/1`, 0.4g or nominal inertia | Convex hulls / fine SDF grid, `self_collision=2` (forces), `tds_bake.coop` primal Newton tail (last 10–15%), full inertia/contact DR | Locomotion transfer gap (contact buzz/slip) or slow contact-heavy manipulation | `go2_walkstand_mmp`, `microduck_rl` (`physics_curriculum.md`), `mjlab_tds` |
| **Neural Network** | Small MLP (BF16) or 256-cell LSTM; privileged state inputs | Function-preserving growth (`MLP → 256 → 512 → 1024 LSTM`), Stage B critic-only warmup, vision/depth modality graft + distillation | Large recurrent policies (30M+ params) or vision students that explore too slowly from scratch | `MMP_Dex` (`GROWTH.md`, `CPLUS.md`), `mmp_visir_parkour` |
| **Environment** | Low ADR, hover/waypoint target, cuRobo/teacher guidance (`85% → 0%`), gentle command ranges | Full ADR, final seat/parkour target, zero guidance, full speed/disturbance/safety constraints | Sparse-reward manipulation or complex parkour where naive PPO stalls | `MMP_Dex` (`ADEPT.md`, `CPLUS.md`) |

## Preserving state across handoffs

### 1. Physics Curriculum Handoff
- Keep **live robot states, delayed actions, weights, Adam moments, observation statistics, and task curriculum** intact.
- Swap only the physics module (e.g. spheres → convex hulls → `tds_bake.coop` primal Newton), zero solver acceleration/impulse warm-starts, and recapture the CUDA graph.
- **Gate transitions on held-out checks** (MicroDuck pattern): e.g., require 3 held-out CPU MuJoCo trials to finish upright within target velocity/drift tolerance; on failure, grant `+250` updates before re-checking instead of blindly switching at a fixed step.

### 2. Neural Network Curriculum Handoffs (`mmp_ppo.curriculum`)
- **Wider MLP (`MMPPPO.continue_from`, `grow_mlp`):**
  - Create the large learner on the same device buffers, call `large.continue_from(small)`, and go on. New units get random
    incoming and zero outgoing weights: the outputs do not change, and the new units learn different features.
  - Adam's step count and the learning rate continue, so a schedule over all iterations stays intact.
  - Worked example: [256, 128] for 85 % of the iterations, then [1024, 512]: 53 → 22 s, 3 points of 270 lost (`MMP_MimicKit`).
- **Function-preserving MLP → LSTM & Width Doubling (`double_lstm_gate_weights`, `expand_readout_for_growth`):**
  - Zero-initialize newly added recurrent rows in the readout layer so outputs at switch time are bit-identical while gradients enter the new cells.
  - When doubling LSTM width (`h0 → 2*h0`), duplicate all 4 gates, biases, and LayerNorm gain/offset so LayerNorm mean/variance remain exact in arithmetic; copy old Adam moments to old parameters and zero moments for new parameters.
  - **Mandatory check:** compare deterministic actions & values before and after growth on identical multi-step histories including episode resets before saving the grown checkpoint.
- **Modality Grafting (`graft_obs_weights`):**
  - Copy shared proprioception input weights & stats + recurrent trunk + head from state teacher into vision student; zero-initialize new RGB/depth input columns.
- **Stage B Critic-Only Warmup (`CurriculumConfig(critic_warmup_iters=20)`):**
  - When loading an imitated actor (Stage A) into PPO (Stage C), initialize a fresh privileged critic and freeze actor weights + actor normalizer for 20 updates. Assert bitwise actor preservation with `verify_actor_frozen(...)`.

### 3. Environment & Guidance Fading
- Anneal planner guidance (e.g. cached cuRobo hover paths `30% → 0%`) or teacher action mixing (`85% → 0%`) smoothly to **strictly zero** well before final updates.
- Never include planner guidance or teacher mixing during evaluation.
