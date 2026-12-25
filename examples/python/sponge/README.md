# Pick up a sponge and wipe a bent pipe

Can a gripper lift the sponge, keep its grasp and reach the far end of the stripe?
Run the [sponge example](../sponge_rub.py) from the Metamorphysics repository root.
The first command checks the motion without a display. The next two open the same
pickup with different renderers.

```bash
python examples/python/sponge_rub.py --pickup --check
python examples/python/sponge_rub.py --pickup --viewer tiny
python examples/python/sponge_rub.py --pickup --viewer pathtracer --fem neohookean
```

## What changes when you switch models?

[foam.py](foam.py) makes a 65 × 40 × 20 mm block with 105 nodes and 288 tetrahedra.
The [CUDA material step](cuda/Sponge.cu) updates velocities before Bullet 4 solves
the contacts. The two full FEM models share Bullet 4's [elastic stress functions](https://github.com/bulletphysics/bullet4/blob/main/src/bullet4/deformable/kernels/deformable_material.h).
The [general tetrahedral API](../../../docs/metamorphysics_quickstart_guide.md#deformables-and-cloth)
uses its own time integration scheme.

| `--fem` | Model | What to compare |
|---|---|---|
| `neohookean` | Neo-Hookean FEM, the default | Compression under the fingers and recovery as the load changes. |
| `corotated` | Corotational FEM | How the sponge bends while the material frame rotates. |
| `reduced` | A moving rigid frame plus 24 elastic modes | Cost and grasp quality when only the precomputed deformation modes are available. |
| `nedo` | Neural Deformable Optimizer | Learned iterative updates with the external checkpoint. |
| `nedo_xpbd` | NeDO with XPBD volume constraints | How volume correction changes compression and slip. |

**For RL**, reduced coordinates can make repeated rollouts cheaper. Test the
trade-off by matching the drive, time step, contact settings and initial state.
Compare elapsed simulation time after warm-up, carry slip and coverage against
the full FEM models. The reduced model here is specific to this sponge. For other meshes and adjustable mode counts, see the
[Bullet 4 deformable demos](https://github.com/bulletphysics/bullet4/blob/main/examples/README.md#deformable-demos).

## Requirements

- Use a CUDA build of Metamorphysics with NumPy, CMake 3.24 or newer, `nvcc`,
  cuBLAS and a Bullet 4 source checkout. The [build](cuda/CMakeLists.txt) looks
  in `third_party/bullet4` and `../bullet4`. Set `B4_DIR` for another location.
  The first run builds `libmmp_sponge.so` in `~/.cache/mmp_sponge/<hash>/`
  by default. Pass `--lib /path/to/libmmp_sponge.so` for an existing build.
- Bullet 4 owns the visualizers. Build Metamorphysics with `MMP_BUILD_TDS=ON`
  to expose the OpenGL binding. The viewer prefers TinyPathTracer when
  available. Use `--viewer tiny` for rasterization. Install `imgui-bundle`
  for the control panel. A custom `--marble-texture` needs Pillow.
- The Wuji tool needs a `Wuji-Hand2-Metamorphysics` checkout. Set `--wuji-dir`
  if it lives outside `~/dev/Wuji-Hand2-Metamorphysics`.
- The NeDO models require the released `checkpoints/2026-12-05.pt` in
  `--nedo-dir` (default `~/dev/nedo`) or an explicit `--nedo-checkpoint`.
  The default `--nedo-backend triton` compiles fused FP16 kernels using
  Triton and a NeDO checkout. `--nedo-backend cuda` uses FP32 cuBLAS.

## Try another tool

```bash
python examples/python/sponge_rub.py --tool wuji --fem reduced --demo
python examples/python/sponge_rub.py --tool wuji --pickup --fem neohookean --viewer pathtracer
python examples/python/sponge_rub.py --tool piper --table --drive servo --viewer pathtracer --help-open
python examples/python/sponge_rub.py --pickup --fem nedo_xpbd
```

With no options the example starts in direct picking mode. `--pickup` runs a
scripted table pickup with the Piper gripper by default. `--table` waits for
manual input. Close with **G**, then drag upward and across the bar.
The servo option limits the force driving the simulated tool.

## Controls

| Control | Effect |
|---|---|
| `1` / `2` / `3` | Select direct mouse picking, Piper gripper, or Wuji Hand 2. Changing tools resets the scene. |
| Right-drag | In direct mode, start on the sponge. In hand mode, move the tool along the vertical plane of the bar. |
| Wheel up / down | With Piper or Wuji, close or open by 2.5% per notch (`Shift` for 0.5% steps). |
| `G`, `[`, `]` | Toggle between open and closed preset. The brackets adjust the preset in 5% increments. |
| `W`/`S`, `A`/`D`, `Q`/`E`, `F` | Fly camera (`Shift` faster). `F` resets camera. |
| Left-drag, middle-drag, Ctrl+wheel | Look around from the eye, pan, zoom (in mouse mode plain wheel zooms). |
| `B` | Place open hand and sponge on the table for manual pickup. |
| `P` | With Piper or Wuji, pick up from table, carry over bar, lower, and wipe. |
| `R` / `T` / `Space` | Reset, run scripted bar stroke, pause or resume. |
| `H` | Toggle ImGui control panel (requires `imgui-bundle`). |
| `V` | Toggle denoising in `TinyPathTracer`. |

## Headless regression checks

The pickup test checks carry height at frame 432 within 5 mm of its target.
It requires at least 100 mm of lateral travel, 28 of 40 stripe cells visited
and no solver overflow. `min_J` is the smallest sampled element volume ratio.
A nonpositive value signals an inversion. The stripe tracks proximity and
does not measure force, wear or real cleaning performance.

```bash
for method in neohookean corotated reduced; do
  python examples/python/sponge_rub.py --pickup --fem "$method" --check || exit 1
  python examples/python/sponge_rub.py --tool piper --drive servo --pickup --fem "$method" --check || exit 1
  for tool in mouse piper; do
    python examples/python/sponge_rub.py --fem "$method" --tool "$tool" --check || exit 1
  done
done
```

Add `nedo nedo_xpbd` and `wuji` when the NeDO checkpoint and `Wuji-Hand2-Metamorphysics` checkout are available.
