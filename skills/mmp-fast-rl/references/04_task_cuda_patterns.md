# Stage 4: Task Kernels in CUDA (`*_task.cu`)

Replace Python-side MDP step loops with flat device-resident CUDA kernels operating directly on `tds_bake`'s state arrays and `mmp_ppo`'s flat buffers (`obs`, `rewards`, `dones`, `time_outs`, `actions`).

## Standard Per-Control-Step Kernel Pipeline
Use `mmp_ppo_buffer_dims` for the padded row sizes in C++ or `ppo.dims` in Python.
The named task kernels below describe an example split. In a captured iteration,
enqueue these operations at each policy step `t`.
1. **`mmp_ppo_act(handle, t, stream)`** — normalizes `obs`, runs actor & critic forward, writes `actions` (width `12` or `32`).
2. **`k_pre`** — action clipping, scaling, default pose offset, soft joint limits, EMA smoothing, warmup scaling, and command delay ring-buffer push (if applicable, e.g. MicroDuck BAM delay).
3. **`k_collide`** *(optional, manipulation/custom)* — custom narrowphase (e.g. one thread per hull × world: bounding-sphere cull → separating axes + Gregorius Gauss-map edge test → face clipping up to 4 points → write warm-started `tds_bake` contact slots). Keep bit-identical tests if later optimizing with Kernel Factory or custom CUDA.
4. **Per physics substep (`s = 0 .. substeps-1`):**
   - **`k_substep`** — actuator torque law (explicit DCMotor clamp, BAM voltage/friction/battery sag, or gravity feedforward), **self-collision detection & opposing penalty torques** (mode `0`: off, `1`: detection for reward only, `2`: detection + opposing forces via link Jacobians).
   - **`tds_bake` / `tds_bake.coop` step** — baked PGS prepare/step kernels or cooperative primal Newton `nw_step`.
5. **`k_post1`** — accumulate rewards (matching source order & weights), contact air-times, terminations vs. time-outs (distinguish `done` vs. `time_out` so PPO bootstraps time-outs properly!), and episode metrics.
6. **`k_cur`** — update task curricula (ADR increments, command velocity ranges, disturbance ramps) directly on device.
7. **`k_post2`** — selective resets for done worlds (randomized poses, root pitch, velocities, goals, DR draws), interval pushes, and write raw `obs` rows (actor `Oa` floats followed by critic `Oc` floats, stride `obs_row = ceil((Oa+Oc)/4)*4`) with observation noise and history shift.
8. **`mmp_ppo_process(handle, t, stream)`** — stores step reward/done/timeout and (in `per_step` norm mode) updates running observation statistics.

## Memory & Logging Best Practices
- **Zero host copies per step:** Keep RNG states (`curandStatePhilox4_32_10_t` or keyed Wang/Feistel hashes), episode accumulators, and TensorBoard sums in pre-allocated device buffers.
- **GPU-side TensorBoard reductions:** Accumulate per-term reward sums and episode counts into small device arrays; synchronize and read to host only once every 10–50 iterations outside the CUDA graph.
- **Prune self-collision pairs statically:** Precompute the reachable colliding pairs over the joint limits (e.g., pruning 310 → 231 pairs in Wuji Hand 2 is bit-identical and free speedup).
