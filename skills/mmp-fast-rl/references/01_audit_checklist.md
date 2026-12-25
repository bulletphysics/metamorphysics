# Stage 1: Source Environment Audit Checklist ("Measure, Don't Assume")

Before writing any CUDA or `tds_bake` code, inspect the **live compiled model and step loop** of the original framework and write a complete `docs/task_spec.md`. Most sim-to-sim transfer failures come from unverified assumptions about the source simulator.

## 1. Physics Engine & Solver Parameters (Measure from Runtime!)
- **Actual backend:** Verify whether Isaac Lab is running **PhysX TGS** or **Newton + MuJoCo-Warp** (e.g., `physics=newton_mjwarp` uses `implicitfast`, pyramidal cones, 100 Newton iterations, `2 x 2.5 ms` substeps, `solref=(1.82ms, 1.375)` from `ke/kd` with `refsafe`, and `friction = max(...)`—NOT PhysX!).
- **Timesteps:** Policy control period (`dt_ctrl`, e.g. 20 ms / 50 Hz), physics step (`dt_sim`, e.g. 5 ms), and solver substeps (`2 x 2.5 ms` or `4 x 5 ms`).
- **Colliders & contact filters:** Dump every active collision geom from the compiled USD/MJCF/URDF (positions, radii, box half-extents, convex hull vertex counts, self-collision pairs). Record which links terminate an episode on contact.
- **Mass, inertia, and frames:** Confirm whether inertia tensors in MJCF/URDF are rotated into link frames (`fullinertia` / `quat`) and whether armature/damping/joint friction live on joints vs. actuators.

## 2. Actuator Model
Record the exact torque law and **when** it is evaluated (once per control step, once per 5 ms step, or every substep):
- **Implicit PD:** `kp`, `kd`, `armature`, `effort_limit`, soft joint limits.
- **Explicit DC motor (`DCMotorCfg`):** Torque-speed curve clamp (`saturation_effort`, `effort_limit`, `velocity_limit`), applied before substeps.
- **Servo / BAM model:** Voltage control law, back-EMF, Coulomb/Stribeck/load-dependent friction, shared battery voltage sag across all joints, command delay (`3–6` physics steps), optional series backlash hinges + output-side encoder feedback.

## 3. MDP Evaluation Cadence & Order
**Critical trap:** Frameworks refresh buffers on different cadences!
- Check whether `joint_acc` is finite-differenced over the **20 ms control step** (as in Isaac Lab Newton MDP2) or the **5 ms physics step** — getting this wrong causes a **5–90× mismatch** in `dof_acc` penalties and teaches the robot to fall!
- Check whether contact air-time sensors accumulate per physics substep or per control step.
- Record the exact intra-step order: `action clip/scale/EMA` → `physics substeps` → `rewards` → `terminations` → `curriculum` → `resets & push events` → `observations + noise`.

## 4. Domain Randomization & Observations
- Startup DR vs. reset DR vs. interval DR (push velocity/force intervals, disturbance ramps).
- Exact actor observation vector layout, history buffer ordering, noise distributions (uniform vs. Gaussian, applied before or after scaling), and separate privileged critic observation layout.
- Check whether the exporter bakes observation normalization into ONNX.

## 5. Learner / PPO Hyperparameters (`mmp_ppo.Config`)
Map every field from `rsl_rl` / `rl_games` into `mmp_ppo`:
- `std_mode`: `"scalar"` (`GaussianDistribution`), `"heteroscedastic"` (`HeteroscedasticGaussianDistribution`), or `"log_std"`.
- `obs_norm_mode`: `"off"` (`obs_normalization=False`), `"per_iter"` (`rsl_rl` 5.5), or `"per_step"` (`rsl_rl` 5.4).
- `use_clipped_value_loss`, `adaptive` vs. fixed/linear LR, `desired_kl`, `clip_param`, `gamma`, `lam`, `entropy_coef`, `value_loss_coef`, `max_grad_norm`, `actor_hidden`, `critic_hidden`, `num_steps_per_env`, `epochs`, `minibatches`.
