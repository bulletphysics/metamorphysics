# Stage 5: Single-CUDA-Graph Rules & Profiling

Capture the rollout, advantage estimation and minibatch updates together to reduce
launch overhead. Profile the kernels too. In the compiled [MimicKit](../../../recipes/mimickit.md)
experiment, graph capture alone saved less than 1% of iteration time.

## Mandatory CUDA Graph Capture Rules
1. **Always run 1 eager warmup iteration before capture.**
   - `mmp_ppo` autotunes cuBLASLt and CUTLASS algorithms and allocates workspaces during the first eager pass. Capturing without warmup fails or records slow fallback plans.
2. **Zero host-device syncs or dynamic allocations inside capture:**
   - No `cudaDeviceSynchronize`, `cudaMemcpy` (host↔device), `.item()`, `.cpu()`, `print(tensor)`, or Python-side branching on GPU values.
   - Pre-allocate all device buffers (`obs`, `rewards`, `dones`, `time_outs`, `actions`, RNG states, TensorBoard accumulators) before capture.
3. **Explicit stream synchronization across PyTorch ↔ custom env streams:**
   - **Real bug caught in Go2 WalkStand:** if an evaluator or wrapper writes actions on PyTorch's default stream and launches env kernels on a non-blocking stream without an event wait (`stream.wait_stream(torch.cuda.current_stream())` / `cudaStreamWaitEvent`), under GPU load the physics reads unfinished actions!
   - Keep the entire captured iteration on one non-blocking stream `s` (`mmp_ppo`'s internal actor/critic fork-join lanes synchronize back to `s` via captured events).
4. **Recapture cleanly on curriculum handoffs:**
   - Whenever you swap physics backends (`PGS → primal Newton`), toggle `self_collision` LOD, change `mmp_ppo` curriculum flags, or grow network width, destroy the old `cudaGraphExec_t`, run 1 eager step on the new setup, and recapture.
5. **Eager vs. Captured Graph Equivalence Test:**
   - Always test 2 iterations eager vs. 2 graph replays from identical initial state and verify parameter agreement (`<1e-4`, or exact bit identity in FP32).

## Zero-Copy Logging, Evaluation and Learning
- **Log on the device:** a small kernel at the end of the captured iteration copies `ppo.stats_ptr()` and `ppo.ep_ptr()` into a
  row of a log. Read the log every 100 iterations.
- **Evaluate in a graph too:** `set_mode(True, False)`, capture 100 policy + env steps, `set_mode(False, True)`.
- **Direct minibatches** (`CurriculumConfig(ordered_minibatches=mmp_ppo.DIRECT)`, BF16) let the rollout write its normalized
  observations where the update reads them. In the specialized MimicKit run with a [1024, 512] network, training
  dropped from 66 to 54 s. Use CUTLASS epilogues, one GPU, shared actor/critic
  observations of at most 1,024 floats, `off` or `per_iter` normalization and a
  rollout length divisible by the minibatch count.
- **Shorter rollouts of more worlds** (16,384 × 8 instead of 4,096 × 32) keep the GPU busier for the same samples.

## Profiling Breakdown (`scripts/bench_graph_template.py`)
Always measure **steady-state iteration time** separately from startup/compile/logging:
- Split time into: **Collection** (physics + collision + task + inference) vs. **Learning** (GAE + PPO minibatch updates) vs. **Graph Overhead**.
- Use `agent.plans()` on the `MMPPPO` instance to verify CUTLASS fused epilogues and BF16 are active (not silently falling back to un-fused FP32).
- Use `nsys profile` on 5 graph replays to locate the single hottest kernel (e.g., `k_collide` or contact row preparation) before optimizing.
- When optimizing a hot kernel (manually or with Kernel Factory), require **bit-identical contact/output regression tests** before swapping it into the build.
