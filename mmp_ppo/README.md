# PPO training and inference from Python

Use the [Python Quickstart Guide](../docs/metamorphysics_quickstart_guide.md#train-and-run-a-policy)
to train a policy whose answer you can check. Then connect it to a robot task
with the same buffer layout. The
[MimicKit recipe](../recipes/mimickit.md) shows how to return the resulting
checkpoint to its original simulator.

[Bullet 4](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo)
owns the native learner. Its `mmp_ppo` target supports training and inference
on CPU and CUDA. See the [C++ and CUDA Quickstart Guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md)
and [native examples](https://github.com/bulletphysics/bullet4/tree/main/examples/cpp_rl)
for applications without a Python runtime.

Metamorphysics provides [the Python wrapper](python/mmp_ppo/__init__.py),
[curriculum tools](python/mmp_ppo/curriculum.py) and
[checkpoint and ONNX conversion](python/mmp_ppo/rsl_rl.py). The normal
CUDA build with `MMP_BUILD_PPO=ON` uses `B4_DIR/extras/mmp_ppo` when present.
The CUDA source in **this directory** supports fallback and standalone builds.
A CPU-only Metamorphysics install omits `metamorphysics.ppo`.

## Check the active installation

```bash
python -m metamorphysics.cli --describe --json
python -c "from metamorphysics import ppo; print(ppo.__file__); print(ppo.build())"
```

Match the wrapper, public header and library when upgrading. A stale shared
library can cause an undefined symbol. Check for a custom `MMP_PPO_LIB` override
(ELU only), then inspect the bundled library and rebuild the editable install
in a clean directory if necessary. The source wrapper can also load a current
local CMake build or compile with NVCC on demand. Use `MMP_PPO_CUTLASS` to
point to the root of a CUTLASS 4.x checkout.

## Connect an environment

1. Determine the padded observations and actions with
   `ppo.dims(actor_obs, critic_obs, actions)`. Set the critic dimension to
   zero to share the actor input. Allocate float32 arrays with
   `obs_row` and `act_row` columns, float32 rewards and uint8 done and
   timeout flags on the same CUDA device. Keep their storage alive.
2. Pass the pointers to `ppo.MMPPPO` as in the quickstart. Call
   `agent.begin_iter(stream)`. At rollout slot `t`, call `agent.act(t, stream)`,
   consume the actions, then write the reward, flags and next observation.
   Call `agent.process(t, stream)` before advancing to the next slot.
3. Finish the rollout with `agent.returns(stream)` and `agent.update(stream)`.
   Run a complete eager iteration before [CUDA graph capture](../skills/mmp-fast-rl/references/05_cuda_graph_rules.md).
   Use one caller stream or explicit inter-stream dependencies. Copy the
   device data at `agent.stats_ptr()` and `agent.ep_ptr()` into a device log
   to defer host synchronization.
4. For **inference**, call `agent.set_mode(deterministic=True, update_norm=False)`,
   fill the observation buffer and call `agent.act(0, stream)` per decision.
   Consume the action means on that stream. Resume exploration with
   `agent.set_mode(deterministic=False, update_norm=True)` before training.

### Save, restore and export

With a trained `agent` from the quickstart, the `rl` dependencies installed
and a writable working directory, run

```python
torch.cuda.synchronize()
agent.save_rsl_rl("policy.pt", iteration=30)
agent.load_rsl_rl("policy.pt", load_optimizer=True)
agent.export_onnx("policy.onnx", verify=True)
```

The wrapper supports `rsl_rl` v5 and legacy layouts. Preserve activation,
observation and action ordering, standard deviation convention, normalizer
statistics and clipping. ONNX export folds observation normalization into the
actor. Feed raw observations to that graph and compare actions with the
original policy on the same batch. For transfer, evaluate in the original task.

## Choose a training configuration

- **Network and normalization.** The default library uses ELU. Select
  `Config(activation="relu")` for the ReLU variant. Gaussian standard
  deviation modes are `scalar`, `heteroscedastic` and `log_std`. Observation
  normalization can be `off`, `per_iter` or `per_step`.
- **Matrix products.** The CUDA implementation uses cuBLAS and cuBLASLt.
  CUTLASS enables fused epilogues and BF16 with FP32 master weights.
  Call `agent.plans()` to inspect the selected kernels. Multi-GPU training
  uses NCCL.
- **Direct minibatches.** Before graph capture, call
  `agent.set_curriculum(ppo.CurriculumConfig(ordered_minibatches=ppo.DIRECT))`.
  Step *t* of world *i* writes normalized observations to minibatch
  `(i + t) % num_mini_batches`, saving a gather. This requires one GPU,
  BF16 with CUTLASS epilogues, one shared actor/critic observation of at most
  1,024 floats, a rollout length divisible by the minibatch count and
  `off` or `per_iter` normalization.
- **Growing networks.** Construct an otherwise compatible learner with wider
  hidden layers and call `large.continue_from(small)`. The transfer preserves
  the policy and value functions, Adam moments, step, learning rate and
  normalizers. Verify output agreement and recapture for the new shapes.
- **Curricula and imitation.** `CurriculumConfig` supports critic-only warmup,
  learning-rate decay, MSE or Huber imitation, running value normalization
  and an action-mean penalty above `bounds_limit` in magnitude. The
  [growth helpers](python/mmp_ppo/curriculum.py) also cover recurrent gates and
  new observation inputs.
- **Adversarial motion priors.** The CUDA discriminator requires ReLU,
  CUTLASS, BF16 and one GPU. Configure it before graph capture and supply
  demonstrations before computing returns. See [the AMP experiment](../recipes/mimickit.md#a-second-test-with-adversarial-motion-priors).

## Test the standalone CUDA fallback

These developer commands run **from this directory** and use the local source
package `mmp_ppo`. The installed package is imported as `metamorphysics.ppo`.

```bash
PYTHONPATH=python python -m mmp_ppo --describe
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/train_ppo_cpp 120 0
PYTHONPATH=python python tests/test_mmp_ppo_unified.py
PYTHONPATH=python python tests/test_rsl_rl_io.py
```

The tests need CUDA-enabled PyTorch. Install ONNX and ONNX Runtime for export
verification. With CUTLASS and BF16 available, try `./build/train_ppo_cpp 120 1`.
See the [paper](https://arxiv.org/abs/2612.29337) for the training approach.
