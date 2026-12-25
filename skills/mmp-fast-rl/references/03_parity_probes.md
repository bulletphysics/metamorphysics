# Stage 3: Physics Parity Probe Gate

**Never write PPO training code before running parity probes.** A 30-second probe catches 90% of silent sim-to-sim transfer bugs.

## Required Probes (`scripts/parity_probe_template.py`)

Run **both** probes in the original simulator (Isaac Lab / mjLab / CPU MuJoCo) and your MMP/TDS world with identical initial poses, nominal masses, and zero DR/noise:

1. **Probe A — Free-Fall / Zero-Action Stand (2–5 s):**
   - Drop the robot from nominal spawn height with zero action (default joint targets).
   - Compare at policy steps `t = 0, 10, 25, 50, 100`:
     - Base height `z` (and slow standing creep)
     - Representative joint angles (e.g., hip/knee/calf)
     - Base orientation (projected gravity)
     - Contact normal forces & foot contact flags
     - `acc² = sum((qdot_t - qdot_{t-1}) / dt_eval)²` (catches both contact buzz and 20 ms vs. 5 ms cadence bugs!)
2. **Probe B — Seeded Random Action Sequence (`N(0, 1)` actions, 1–2 s):**
   - Feed the exact same pre-generated action tensor to both simulators.
   - Verify actuator response (torques, velocity clamping, command delay, battery sag if BAM) and joint trajectories track within expected contact-model tolerance (~1% for `tds_bake.coop` primal Newton vs. MuJoCo-Warp).
3. **Probe C — Single-Step Task Term Parity:**
   - Feed identical states into both the original framework's reward/observation/termination functions and your CUDA `*_task.cu` kernels.
   - Assert every individual reward term, observation channel, and termination flag matches to `<1e-4` (FP32).

## Diagnostic Checklist When Probes Disagree
- `acc²` off by 5–90× → check whether source computes `joint_acc` over 20 ms control steps vs. 5 ms substeps, or whether PGS has contact buzz (needs `cfm` + warm-starts).
- Robot falls or tilts opposite way → check quaternion convention (`wxyz` vs. `xyzw`), joint axis signs, or joint index ordering.
- Feet slide or stick → check friction combine rule (`max` vs. `sqrt(a*b)`), `linear_slop` (`5 mm` vs. `1 mm`), or contact recycling.
- Actuators sluggish or overshoot → check whether torque limits/PD run once per 5 ms step vs. every substep, or missing armature/damping.
