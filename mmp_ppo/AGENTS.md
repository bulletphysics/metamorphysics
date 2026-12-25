# AGENTS.md — mmp_ppo

## Choose the right checkout

- [Bullet 4](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo)
  owns the native CPU and CUDA learner, its C and C++ API and the
  [native training and inference examples](https://github.com/bulletphysics/bullet4/tree/main/examples/cpp_rl).
- This directory supplies the Python wrapper, checkpoint conversion and curriculum
  helpers. Its CUDA sources support standalone and fallback builds. The parent
  [CMake project](../CMakeLists.txt) prefers Bullet 4's native implementation
  for CUDA builds. CPU-only Python builds omit PPO.
- TDS owns the dynamics and cooperative Newton kernels. Metamorphysics binds them
  through `metamorphysics.tds_bake`. Bullet 4 owns the visualizers.
- Read the [Python example](../docs/metamorphysics_quickstart_guide.md#train-and-run-a-policy)
  and [MimicKit Rosetta Stone](../recipes/mimickit.md) before adapting a task.
  Record the active wrapper and library paths before investigating mismatches.

## Installed CUDA package

```bash
python -m metamorphysics.cli --describe --json
python -c "from metamorphysics import ppo; print(ppo.__file__); print(ppo.build())"
```

## Standalone fallback tests from this directory

```bash
PYTHONPATH=python python -m mmp_ppo --describe
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/train_ppo_cpp 120 0
PYTHONPATH=python python tests/test_mmp_ppo_unified.py
PYTHONPATH=python python tests/test_rsl_rl_io.py
```

The reference tests need CUDA-enabled PyTorch. Use the `rl` extra for ONNX.
See [README.md](README.md) for BF16, direct minibatches and AMP requirements.

## Local files
- `include/mmp_ppo.h` — C/C++ public API (`MmpPpoConfig`, `MmpPpoCurriculum`, `mmp::Ppo` RAII wrapper)
- `src/MMP_PPO.cu` — Unified plain-CUDA PPO implementation (scalar/heteroscedastic/log_std, off/per_iter/per_step norm, BF16/TF32 CUTLASS, NCCL, curriculum/imitation hooks)
- `src/MMP_PPO_SimBa.cu` — SimBa residual-block PPO variant
- `python/mmp_ppo/__init__.py` — Unified Python wrapper over `libmmp_ppo.so`
- `python/mmp_ppo/rsl_rl.py` — `rsl_rl` v5 + legacy checkpoint loader/exporter (params, normalizers, Adam moments) and standalone ONNX exporter with baked normalizer
- `python/mmp_ppo/curriculum.py` — 3-axis curriculum helpers (`StageSpec`, `GateResult`, `verify_actor_frozen`, `graft_obs_weights`, `double_lstm_gate_weights`, `expand_readout_for_growth`, `grow_mlp`)

## Compatibility
- `MMP_PPO.cu` builds two libraries: `libmmp_ppo` (ELU) and, with `MMP_PPO_RELU`, `libmmp_ppo_relu`. In the source "elu" means
  the library's activation. A checkpoint does not record it: use the activation it was trained with.
- Keep `MmpPpoCurriculum` (including `bounds_limit`), the ctypes layout and shared library in sync. Rebuild all callers when an ABI changes.
- SimBa has its own implementation. Check which features it supports before enabling MLP options.
- The CUDA discriminator needs the ReLU build with CUTLASS, BF16 and a single GPU. Set it up before capture.
