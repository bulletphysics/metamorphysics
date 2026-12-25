# Metamorphysics agent and contributor guide

Use the [Python quickstart](docs/metamorphysics_quickstart_guide.md) for a first experiment and
[llms.txt](llms.txt) to find recipes, skill references and native source.
For feature work, inspect the actual binding, run a small headless check and
report the command, device, expected and observed values. Keep both agent
indexes identical.

## Work in the right repository

- **Bullet 4** owns native physics, CPU and CUDA PPO training and inference in
  `extras/mmp_ppo`, native trainers and evaluators in `examples/cpp_rl`, the
  Example Browser and `examples/visualizer`. See its `AGENTS.md` and
  `docs/agent_gotchas.md` for engine conventions and build details.
- **TDS** owns native dynamics, robot assets, code generation and cooperative
  Newton kernels. See the TDS agent guide when touching those paths.
- **Metamorphysics** owns Python bindings, helpers, `metamorphysics.ppo`,
  curriculum and checkpoint tools, Python TDS modules under `bindings/tds`,
  WGSL export, examples, recipes and skills. The local `mmp_ppo` tree includes
  a fallback CUDA implementation. CMake prefers Bullet 4's native source.
- Real-to-sim-to-real is a core research direction. The hardware experiments
  and live parallel robot twin in the paper are outside this release.

## Build and verify

Use an activated Python 3.12 environment. See the
[installation steps](docs/metamorphysics_quickstart_guide.md#build-and-install) for prerequisites.

```bash
python -m pip install -r requirements.txt
CMAKE_ARGS="-DB4_CPU=ON -DB4_CROSS_PLATFORM_DETERMINISTIC=ON -DMMP_BUILD_TDS=OFF -DMMP_BUILD_BROWSER=OFF" \
  python -m pip install --no-build-isolation -e . -C build-dir=build/quick-cpu
python -I tests/smoke.py
python -I -m pytest -q tests/test_metamorphysics.py tests/test_primal_newton.py
python -m metamorphysics.cli --describe --json
```

For a CUDA build with a sibling Bullet 4 checkout, use a separate build directory.

```bash
CMAKE_ARGS="-DB4_CPU=OFF -DB4_DIR=$PWD/../bullet4" \
  python -m pip install --no-build-isolation -e . -C build-dir=build/quick-cuda
python -I -m pytest -q tests/test_metamorphysics.py tests/test_primal_newton.py
MMP_TEST_BACKEND=cuda python -I -m pytest -q tests/test_primal_newton.py
```

Use [the PPO guide](mmp_ppo/README.md) for source-only probes and checkpoint
tests. The installed module and `PYTHONPATH=mmp_ppo/python python -m mmp_ppo --describe`
can resolve different native libraries.

## Code Style
- **C++ / CUDA:** `.clang-format` (`BasedOnStyle: Google`, `ColumnLimit: 120`, `SortIncludes: false`). Format only touched lines/files.
- **Python:** PEP 8 / `ruff` (`line-length = 120`).

## Gotchas

Build and install:
- **Is your edit even running?** The `bullet4_mmp_release` env may hold a **non-editable** install built in
  `build-release/`. Then source edits do nothing until you reinstall. Check with
  `python -I -c "import metamorphysics; print(metamorphysics.__file__)"`. Reinstall with:
  ```bash
  CMAKE_ARGS="-DB4_DIR=$PWD/../bullet4 -DMMP_BUILD_TDS=ON -DMMP_TDS_DIR=/path/to/tiny-differentiable-simulator \
    -DCMAKE_BUILD_TYPE=Release" pip install --no-build-isolation . -C build-dir=build-release
  ```
  Without `--no-build-isolation`, pip downloads the build dependencies again. Keep `build-release/`; it is gitignored.
- **Run tests with `python -I`, from outside the build tree** (`tests/smoke.py`). Otherwise a stray `.so` in the
  current directory or on `PYTHONPATH` shadows the installed module.
- **With TDS enabled, import the bundled modules as** `metamorphysics.pytinydiffsim`, `.pytinyopengl3`, `.pytinykernels` and
  `.tds_bake`. Use these qualified imports to select the bundled versions.
- **Which TDS gets bundled:** `MMP_BUILD_TDS` defaults on when the checkout and required CppAD headers are detected at first configure. TDS is found from `MMP_TDS_DIR`, then `$TDS_ROOT`, then
  `third_party/`, then `../tiny-differentiable-simulator`. Vendored copies in other repos lag behind the TDS
  development branch, so pass `MMP_TDS_DIR` explicitly.
- **Which Bullet 4 gets used:** `-DB4_DIR`, then `$B4_DIR`, then `third_party/bullet4`, then `../bullet4`. A
  Bullet 4 change needs a metamorphysics rebuild and reinstall before Python sees it.

Bullet 4 behaviour seen from Python:
- `World` calls `setCenterOfMassOffsets(false)` (`bindings/metamorphysics_module.cpp`). The render kernels
  (`SyncBodyTransformsToVbo`, `PackTransforms`) and the pose reads use raw COM-frame body buffers. Don't turn
  offsets on until those use `getBodyPose`.
- `set_inertia_model` accepts `"exact"` (aliases `"auto"`, `"shape"`) or `"aabb"`. `"bullet"` throws. `mabd` and
  `set_use_mpr*` were removed on purpose, so don't add them back.
- The bindings lag behind the Bullet 4 C++ API. Shape queries, sensors and events, D6/gear/rack joints and angular
  drives are not exposed yet, so inspect `help(mmp.NativeWorld)` and `bindings/metamorphysics_module.cpp` for the exact API.
- Call `w.finalize()` once, after adding all shapes, bodies, constraints and robot groups, and before stepping.
- Bodies cannot be removed in the middle of a rollout. To disable collisions for a body, clear both
  `contype` and `conaffinity` using `set_body_collision_filters`. Distinct nonnegative world IDs
  isolate bodies. ID `-1` shares a body across worlds.

RL and CUDA graphs (details: `skills/mmp-fast-rl/references/05_cuda_graph_rules.md` and
`07_gotchas_and_verification.md`):
- Run one eager iteration before capturing a graph; it autotunes cuBLASLt/CUTLASS and allocates workspaces.
- When actions come from PyTorch's stream, make the env stream wait on it. A missing wait silently corrupted
  Go2 training under load.
- Rewards and sensors must match the source task's cadence (for example `joint_acc` every 20 ms, not every 5 ms).
- Headline results are measured in the unmodified source simulator, never in the simplified training physics.

Repo hygiene:
- **Lockstep versioning with Bullet 4:** Keep `metamorphysics/VERSION` and `metamorphysics/pyproject.toml` (PEP 440,
  currently `4.0.0a0`) in lockstep with `bullet4/VERSION` (SemVer 2.0, currently `4.0.0-alpha`, mapped 1:1 via
  `-alpha`↔`a0`, `-alpha.N`↔`aN`, `-beta.N`↔`bN`, `-rc.N`↔`rcN`, `4.0.0`↔`4.0.0`) and `B4_BULLET_VERSION` /
  `B4_VERSION_STRING` in `bullet4/src/bullet4/common/scalar.h`. `CMakeLists.txt` fails configure on version drift
  (temporary local override: `-DMMP_ALLOW_VERSION_MISMATCH=ON`).
- Preserve local push restrictions. Leave commits and pushes to the user unless explicitly requested.

## Porting RL Environments
Load [skills/mmp-fast-rl/SKILL.md](skills/mmp-fast-rl/SKILL.md) and check [recipes/README.md](recipes/README.md) (Rosetta Stone index) before porting any Isaac Lab / mjLab / MuJoCo task to Bullet 4 + TDS + `mmp_ppo`. See [llms.txt](llms.txt) for raw documentation links.
