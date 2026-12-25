# Metamorphysics examples

Start with a stack of boxes. Then try balancing a stone tower, grasping a cube with two
fingers or turning a cube in a robot hand. For setup and a first script, see the
[Python Quickstart Guide](../docs/metamorphysics_quickstart_guide.md). Run the commands below from the
**Metamorphysics repository root** in the environment where you installed the bindings.

> **Prompt for a coding agent** — Run the CPU box stack. Record the backend, time step,
> frame count and final heights. Repeat with the primal Newton solver. Explain the
> difference using the solver settings and the source. Give me the commands and
> report any missing dependencies.

```bash
python -m metamorphysics.cli --describe
python examples/python/hello_boxes.py --device cpu --solver pgs
python examples/python/hello_boxes.py --device cpu --solver primal_newton
python examples/python/articulated_primal_newton_demo.py --device cpu
```

The first two simulations should leave the stack above the plane. The last example
checks a coupled system with a robot base near z = 0.10 m and a block near z = 0.30 m.
Use `--device cuda` on a CUDA build to repeat these runs on a GPU.

## Choose a Python experiment

Append the arguments in the last column to `python examples/python/<script>`.
Use `--help` on that script to see the available devices, assets and controls.
A short `--steps` run exercises the simulation. A `--check` run tests a scene-specific
outcome and may need a complete trajectory. Several examples default to CUDA.

| Script | What to look for | First run without a window |
|---|---|---|
| [hello_boxes.py](python/hello_boxes.py) | Compare solver settings on a rigid-body stack. | `--device cpu --solver pgs` |
| [articulated_primal_newton_demo.py](python/articulated_primal_newton_demo.py) | Resting heights in a coupled rigid and articulated solve. | `--device cpu` |
| [example_browser_demo.py](python/example_browser_demo.py) | Register a Python scene alongside native C++ samples. Requires the browser binding. | `--cpu --sample "Python Wave Grid" --headless --steps 5` |
| [render_boxes.py](python/render_boxes.py) | Box piles, contact counts and final speeds. Explore how poses reach a renderer. | `3 4 3 --cpu --headless --steps 20` |
| [cairn.py](python/cairn.py) | Check whether towers of irregular convex stones settle without toppling. | `--check` |
| [dominoes.py](python/dominoes.py) | Follow a cascade through concentric rings. Try `--spiral` too. | `--headless --steps 120` |
| [terrain.py](python/terrain.py) | Check a static triangle mesh for dropped bodies and surface clearance. | `--check` |
| [sdf_dcd.py](python/sdf_dcd.py) | Signed distance field contacts. Try `--scene gears` after the box scene. | `--headless --steps 10` |
| [humanoids_one_world.py](python/humanoids_one_world.py) | Many robots sharing one collision space. They can fall against each other. | `--headless --steps 10` |
| [piper_pick.py](python/piper_pick.py) | Grasp, lift and hold a 2 cm cube with friction and force-limited fingers. | `--headless --check` |
| [piper_imgui.py](python/piper_imgui.py) | Edit a pick sequence with the ImGui panel. Press **Resume** in the viewer. | `--headless --check` |
| [sponge_rub.py](python/sponge_rub.py) | Compare Neo-Hookean, corotational and reduced models during a pickup and wipe. [CUDA setup and controls](python/sponge/README.md). | `--pickup --check` |
| [wuji_hand.py](python/wuji_hand.py) | A trained CUDA policy turns a cube in hand. Requires a native evaluator. | `4096 --headless --steps 500 --check` |
| [nvidia_dex.py](python/nvidia_dex.py) | Rizon 4s and Sharpa Wave peg insertion. Requires the external Dex project and checkpoint. | `4096 --headless --steps 600 --check --dex-root ../MMP_Dex` |

The two Piper pick examples use [a pinned asset cache](python/common/piper_pick_assets.py).
Allow network access for missing files on the first run or supply a populated
`--asset-dir`. These are simulated grasps. For the experiments that run a digital
twin alongside a physical arm, see [Real2Sim2Real](../docs/metamorphysics_quickstart_guide.md#compare-a-prediction-with-a-measurement).

## Deformable samples in the Example Browser

Run `python examples/python/example_browser_demo.py --sample "Piper Deformable Grasp" --viewer tiny`.
Switch the object between **Soft Cube (FEM)**, **Reduced Cube (Modal)** and
**Soft Cloth**. The [native browser](https://github.com/bulletphysics/bullet4/blob/main/examples/README.md#deformable-demos)
uses its compiled backend. The [Python exercise](../docs/metamorphysics_quickstart_guide.md#deformables-and-cloth)
shows how to create and pin a tetrahedron directly.

## See and record the simulation

Bullet 4 owns the [OpenGL and TinyPathTracer visualizers](https://github.com/bulletphysics/bullet4/tree/main/examples/visualizer)
and the [Example Browser](https://github.com/bulletphysics/bullet4/tree/main/examples/browser).
Metamorphysics exposes them through Python. Build with `MMP_BUILD_BROWSER=ON` for
`b4_browser`. The lower-level `metamorphysics.pytinyopengl3` and optional CUDA
`metamorphysics.pytinypathtracer` modules come through `MMP_BUILD_TDS=ON`.

```bash
python examples/python/example_browser_demo.py --cpu --sample "Python Wave Grid" --viewer tiny
python examples/python/example_browser_demo.py --sample "Python Wave Grid" --viewer pathtracer
python examples/python/render_boxes.py 3 4 3 --viewer pathtracer --steps 60 --screenshot boxes.png
```

The first two commands render the same Python-defined animation. Press **P** in
the Example Browser to switch renderers. The last command needs a rendering
context and a CUDA path tracer. For a camera that follows a physics experiment,
see [Visualizer and path tracer](../docs/metamorphysics_quickstart_guide.md#visualizer-and-path-tracer).

### Open a scene or compare engines

- [b4_io](python/b4_io/) provides FlatBuffers scene and replay helpers, URDF and
  MuJoCo XML import/export, and [LeRobot v3 export](python/b4_io/lerobot_export.py).
  Install `flatbuffers` for the Python file plugin and `mujoco` for MJCF import.
  Use `python examples/python/example_browser_demo.py --open path/to/robot.urdf`
  with your model, or `--b4 path/to/scene.b4` for a saved scene.
- `python examples/python/example_browser_demo.py --compare` enables the
  [backend comparison plugin](python/backends/). External Newton STEEL and
  MuJoCo Warp paths require their respective installations and Warp.
- For standalone Newton comparisons, see [dominoes](python/newton/example_newton_dominoes.py)
  and [Piper pick](python/newton/example_newton_piper_pick.py). Install the Newton
  examples dependencies and use `--viewer null` to run without a display.
  Match simulated time, initial conditions and control rates when comparing solvers.
  Bullet 4's built-in primal Newton solver runs independently of Newton Physics.

## Play a policy or train one

The [native C++/CUDA trainers and evaluators](https://github.com/bulletphysics/bullet4/tree/main/examples/cpp_rl)
live in Bullet 4. See the [Bullet 4 Quickstart Guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md)
and [native PPO library](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo)
for CPU and CUDA training and inference. For the Python CUDA wrapper, use
[metamorphysics.ppo](../mmp_ppo/README.md).

- **Wuji Hand 2** uses `libwuji_eval.so` built from the Wuji bundle in Bullet 4.
  Pass `--lib ../bullet4/build-cuda/examples/cpp_rl/libwuji_eval.so` for that
  build layout, or set `B4_WUJI_LIB`. A standalone build puts the library under
  `../bullet4/build-cpp-rl/`. The example reads the [Wuji data](../docs/wuji/).
- **NVIDIA Dex** uses the separate `MMP_Dex` checkout. The default randomized
  task loads a recurrent policy from `runs/peg-dat/adapt-guard/C/last.npz`.
  `--policy upright` selects the earlier assisted task. Use `--checkpoint` for
  a matching custom checkpoint. The viewer also needs `renders/visuals.npz`.
- **Port a task** using the [Rosetta Stones](../recipes/README.md) and the
  [mmp-fast-rl skill](../skills/mmp-fast-rl/SKILL.md). Define a successful
  rollout and save a baseline in the source simulator first.

## Train CartPole in a web browser

Serve the [standalone CartPole example](webgpu_rl/index.html) and visit
[localhost:8000](http://localhost:8000/).

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory examples/webgpu_rl
```

WebGPU runs the rollout, advantage calculation, PPO update and Adam optimizer.
A JavaScript CPU path is available when WebGPU is unavailable. Watch episode
lengths, disturb the poles, then change gravity to see how the policy adapts.
See [browser recipes](../docs/metamorphysics_quickstart_guide.md#run-in-a-web-browser) for the WebAssembly viewer and the
CUDA-to-WGSL workflow, and [architecture](../docs/architecture.md) for the
simulation pipeline.
