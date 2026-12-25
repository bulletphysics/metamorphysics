# Stage 7 — Verify the port and measure transfer

## Hard-Won Pitfalls (Real Failure Modes Already Hit)
1. **20 ms vs. 5 ms `joint_acc` cadence (Go2 WalkStand):** Isaac Lab Newton MDP2 refreshes `joint_acc` and contact sensors once per 20 ms control step, not per 5 ms physics step. Computing it at 5 ms caused a 5–90× `dof_acc` penalty mismatch and made early policies learn to fall.
2. **PGS contact buzz at rest (Go2 WalkStand):** Raw PGS stood 1–2 cm high and buzzed (`acc² ≈ 2.2M`). Adding `cfm = 1e-2` with warm-started impulses dropped rest `acc²` to `3`, and a 150-iteration `tds_bake.coop` primal Newton tail eliminated standing shake in Isaac Lab at a cost of 0.1 s.
3. **Contact slop & recycling (MicroDuck):** Default `5 mm` linear slop + contact recycling cut forward walking speed in half in Bullet 4 TGS replay (`0.036 m/s` vs `0.071 m/s`). Check `linear_slop` (`0.3–1 mm`) and sole contact models explicitly.
4. **Leg-clipping exploit without self-collision (Unitree G1):** Training long without self-collision makes policies pass legs through each other (58% fall rate in MuJoCo). Adding `--physics.switch "self_collision=2@1000"` cut MuJoCo falls from 58% to 0.4–2.1%.
5. **Cross-stream race condition (Go2 WalkStand):** Feeding actions from PyTorch's stream into a non-blocking env stream without an explicit stream wait caused silent corruption under GPU load.
6. **Unbaked ONNX normalizer (MicroDuck / Wuji):** Always export ONNX with the running observation normalizer baked into the graph and assert `max(|onnx(x) - mmp_ppo(x)|) < 1e-5`.
7. **Wide vision obs overflowing 1024 threads/block (MMP_Dex):** Always use 2D tiling (`blockIdx.y`) for observation normalizer kernels when `obs_dim > 1024` (already fixed in unified `mmp_ppo`).
8. **CMake chose sm_75 (mmp_ppo):** `CMAKE_CUDA_ARCHITECTURES` set after `project()` has no effect; the library then fails with "no CUTLASS configuration runs". Set it before `project()` or pass `-DCMAKE_CUDA_ARCHITECTURES=native`.
9. **Stale prebuilt library:** a `build/libmmp_ppo.so` from before a source change was loaded silently. The source wrapper checks timestamps for that local CMake build. Explicit overrides and bundled libraries take precedence, so also check the resolved library path.
10. **Speedups need one clock:** a framework's log often includes startup and evaluations. Quote training time against training time, and the totals separately (MimicKit: 703.9 s of 766 s are training).

## Verification checklist

Record which checks ran. Script names below refer to external task projects.

1. **Source evaluation**
   - Every headline success rate, return, fall rate, and tracking error **must** be measured in the **unmodified target simulator** (original Isaac Lab, mjLab / MuJoCo-Warp, or CPU MuJoCo) using identical seeds, episode durations, and DR/noise configs (`cross_eval.py`).
   - For manipulation, run offline **mesh & contact penetration audits** (`audit_robot.py`, `audit_grip.py`) on recorded rollouts—high reward in approximate contact physics does not certify collision-free grasping or mechanical seating.
2. **Mandatory 3-Arm Curriculum Ablation:**
   Whenever you introduce a physics or network curriculum, run matched-seed comparisons on an idle GPU:
   - **Arm 1 — Curriculum** (fast early → high-fidelity tail)
   - **Arm 2 — Fast-only throughout** (tests whether the high-fidelity stage improves transfer)
   - **Arm 3 — Final-fidelity throughout** (compare at matching sample counts, then matching wall time)
   - Plus the **Original Framework Baseline** (Isaac Lab / mjLab + PyTorch).
3. **Invariant Unit Tests:**
   - `mmp_ppo` single-step / multi-epoch parity vs. PyTorch / `rsl_rl` reference.
   - Eager vs. captured CUDA graph equivalence.
   - Function-preserving network growth exact output check + Stage B bitwise actor freeze check.
4. **Honest Reporting:**
   - For motion imitation, include reference-discriminator style and foot slip. See [MimicKit](../../../recipes/mimickit.md).
   - Report sub-skills separately (e.g., reach, pickup, lift, hold, mesh overlap, falls during walk vs. stand).
   - Never substitute an assisted, earlier, or simplified-stage checkpoint when an unassisted final stage fails. Record checkpoint SHA-256 hashes alongside every evaluation table and video.
