# Metamorphysics

[**Paper**](https://arxiv.org/abs/2612.29337) · [**Metamorphysics Quickstart Guide**](docs/metamorphysics_quickstart_guide.md) · [**Example Browser**](docs/metamorphysics_quickstart_guide.md#start-with-the-example-browser) · [C++ guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md)

Metamorphysics brings together the **Python bindings, examples and coding
agent workflows** for [Bullet 4](https://github.com/bulletphysics/bullet4)
and [Tiny Differentiable Simulator](https://github.com/bulletphysics/tiny-differentiable-simulator).
Bullet 4 runs physics, PPO training and inference in native C++ and CUDA
or on a multithreaded CPU. Use Python to build a scene, control a robot
and compare its motion with your prediction.

This early **4.0.0-alpha** release follows
[Bullet 4's `VERSION`](https://github.com/bulletphysics/bullet4/blob/main/VERSION).
Python reports the same release as `4.0.0a0`.

## Start with your coding agent and the Example Browser

> Read AGENTS.md, llms.txt and docs/metamorphysics_quickstart_guide.md. Check my Python build.
> Run Piper ImGui headlessly for 20 steps, then open it in the Example
> Browser if a display is available. Switch to Python Wave Grid and show
> me how to change the amplitude in the Python code.

With the [browser installed](docs/metamorphysics_quickstart_guide.md#build-and-install), run this
from the Metamorphysics root.

```bash
python examples/python/example_browser_demo.py --sample "Piper ImGui" --viewer tiny
```

This opens the **same C++ Example Browser** as Bullet 4, including its
native samples, camera controls and renderers. Look under **File → Examples**
for the Python scenes. The [quickstart](docs/metamorphysics_quickstart_guide.md#drop-a-cube) also
walks through a CPU simulation without a window. For existing PyBullet
projects, see the [migration guide](docs/pybullet_metamorphysics_migration_guide.md).

## Pick an experiment

| Explore | Start here |
|---|---|
| **Real-to-sim-to-real** | [Read about the Piper experiments](docs/metamorphysics_quickstart_guide.md#compare-a-prediction-with-a-measurement) and try an offline comparison with simulated arms. |
| **Physics and robotics** | [Control two arms, query contacts and deform a solid](docs/metamorphysics_quickstart_guide.md#control-two-robot-arms). Explore [Python samples](examples/README.md) from falling boxes to a hand manipulating a cube. |
| **Visual simulation** | [Draw a scene or switch to the path tracer](docs/metamorphysics_quickstart_guide.md#visualizer-and-path-tracer). [Run physics and learning in a browser](docs/metamorphysics_quickstart_guide.md#run-in-a-web-browser) with WebAssembly and WebGPU. |
| **Learning and inference** | [Train your first policy](docs/metamorphysics_quickstart_guide.md#train-and-run-a-policy), then follow [Rosetta Stone recipes](recipes/README.md), including [MimicKit](recipes/mimickit.md). Use the [agent skill](skills/mmp-fast-rl/SKILL.md) to port a task and check transfer. |
| **Algorithms** | [Follow a simulation step](docs/architecture.md), [generate kernels with tds_bake](bindings/tds/tds_bake/README.md) or [use Metamorphysics as a Newton solver](newton_solver/README.md). |

## Try the accelerated projects

Both projects use NVIDIA CUDA. Follow each repository's setup instructions to try it.

- [mmp_mimickit](https://github.com/metamorphysics/mmp_mimickit) trains a humanoid
  to perform a spin kick or imitate locomotion. Evaluate the policy in MimicKit.
- [mmp_sgs_uwlab](https://github.com/metamorphysics/mmp_sgs_uwlab) lets you watch
  a trained UR7e arm pick up an M16 nut and thread it onto a bolt, then train
  your own policy for the UW Lab task.

## Build from source

Follow the [installation steps](docs/metamorphysics_quickstart_guide.md#build-and-install) for
CPU, CUDA, desktop or headless builds. The [verification examples](docs/metamorphysics_quickstart_guide.md#check-your-results)
show what to measure after installing.

## Where the code lives

- [Bullet 4](https://github.com/bulletphysics/bullet4) owns the C++/CUDA and
  multithreaded CPU physics engine, native PPO training and inference in
  `extras/mmp_ppo`, [C++ RL examples](https://github.com/bulletphysics/bullet4/tree/main/examples/cpp_rl),
  the Example Browser and [visualizers](https://github.com/bulletphysics/bullet4/tree/main/examples/visualizer).
- [TDS](https://github.com/bulletphysics/tiny-differentiable-simulator) supplies
  articulated dynamics, robot data, code generation and cooperative Newton kernels.
- **Metamorphysics** owns [Python bindings](bindings/), [robot helpers](python/),
  [the PPO wrapper](mmp_ppo/README.md), the Python baker, WGSL export, examples,
  recipes and skills.

## Research

Erwin Coumans, Eric Heiden and Stan Birchfield (2026).
[Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](https://arxiv.org/abs/2612.29337). The hardware experiments
and live robot twin are outside this release. Try the
[simulation exercise](docs/metamorphysics_quickstart_guide.md#compare-a-prediction-with-a-measurement) to compare predictions with measurements.

## License

Metamorphysics is released under the [Apache License 2.0](LICENSE).
See [LICENSES](LICENSES/README.md) for third-party code, models and other assets.
The Microduck meshes have separate [noncommercial terms](docs/microduck/assets/LICENSE-MODELS.md).

## How this code was written

Bullet 4's heritage is primarily Bullet 3's OpenCL GPU pipeline, plus recent learnings from other engines, including Box3D, Jolt, MuJoCo and Newton Physics.

Most of Metamorphysics was written by hand, and so were Bullet 4 and Tiny Differentiable Simulator (TDS), which it builds on.

Large language models were used mainly to translate and clean up code.

- OpenCL to CUDA, and CUDA to WebGPU (WGSL)
- C++ to WebAssembly, for the browser demos
- clean-up of build issues, warnings, naming, comments and documentation

Work done with the help of AI coding agents is marked in the git history. Those commits name the agent in a `Co-Authored-By` line.

## Citation

**If you use Metamorphysics, Bullet 4, or one of the optimization repositories in your research, please cite:**

```bibtex
@misc{coumans2026metamorphysicsgpuphysicsengine,
      title={Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics},
      author={Erwin Coumans and Eric Heiden and Stan Birchfield},
      year={2026},
      eprint={2612.29337},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.29337},
}
```
