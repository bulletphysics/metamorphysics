# Metamorphysics licenses and notices

Metamorphysics is released under the [Apache License 2.0](Apache-2.0.txt).
This is a copy of the repository's root `LICENSE`. The Python distribution
includes this collection in its `.dist-info/licenses/` directory.

The tables below identify the components covered by each notice. Some are
optional or belong to separate projects. In particular, **the Microduck
meshes are licensed for noncommercial use under CC BY-NC-SA 4.0**.
See the [model attribution and changes](Microduck-models.md) and
[full terms](CC-BY-NC-SA-4.0.txt).

## Code and assets in this repository

| Component | Location | License and attribution |
|---|---|---|
| TDS bindings, Newton examples and NeDO cloth code | `bindings/tds/`, `examples/python/newton/`, `examples/python/sponge/` | [Apache 2.0](Apache-2.0.txt). The NeDO copy in `cuda/LICENSE.nedo` matches the root license. |
| Bullet deformable material implementation | `examples/python/sponge/cuda/Sponge.cu` | [Original zlib notice](Sponge-Zlib.txt) |
| Pollen Robotics Microduck | `docs/microduck/assets/meshes.bin` | [Upstream model terms](Microduck-upstream-models.md), [converted meshes](Microduck-models.md), [CC BY-NC-SA 4.0](CC-BY-NC-SA-4.0.txt) |
| Wuji Hand 2 | `docs/wuji/assets/`, `examples/python/wuji_hand.py` | [Model and meshes, MIT](Wuji-description-MIT.txt). The [upstream task](https://github.com/wuji-technology/wuji-isaaclab/tree/be53b71) has an [Apache 2.0 license](Wuji-isaaclab-Apache-2.0.txt) and [notices](Wuji-isaaclab-NOTICE.txt). |
| AgileX Piper meshes and derived data | `examples/python/assets/piper/`, `examples/python/sponge/assets/piper/` | [MIT](Piper-MIT.txt) |
| SDF-DCD shapes and scenes | `examples/python/assets/sdf_dcd/`, `examples/python/sdf_dcd.py` | [MIT](SDF-DCD-MIT.txt) |
| MuJoCo Playground humanoid | `examples/python/assets/humanoid/` | [Apache 2.0](Humanoid-Apache-2.0.txt) |
| Holiday scene bunny and lettering | `examples/python/assets/holiday/` | [NVIDIA Warp](NVIDIA-Warp-Apache-2.0.txt) and [Liberation Fonts](Liberation-Fonts.txt) |
| Procedural chess scene | `examples/python/pathtracer_chess.py` | NVIDIA Warp-OptiX, [Apache 2.0](Apache-2.0.txt) |
| Dashboard | `dashboard/site/vendor/chart.umd.min.js` | [Chart.js 4.5.1](Chart.js-MIT.md) and [@kurkle/color 0.3.2](kurkle-color-MIT.md), both MIT |

The path tracer can download additional scenes on demand. Run
`python examples/python/pathtracer_demo.py --list` to see the credits for
each scene. Keep the credits with renders as described in that example.

## Native builds and source distributions

The source archive includes parts of [Bullet 4](https://github.com/bulletphysics/bullet4)
and, when present, [Tiny Differentiable Simulator](https://github.com/bulletphysics/tiny-differentiable-simulator).
The files below come from Bullet 4 revision `79d7732` and TDS revision `a016087`.
For another revision, check the notices in the corresponding source tree.

| Component | License and attribution |
|---|---|
| Bullet 4 | [Apache 2.0](bullet4/Apache-2.0.txt), [Bullet heritage](bullet4/Zlib.txt), [Box3D](bullet4/Box3D-MIT.txt), [Jolt Physics](bullet4/JoltPhysics-MIT.txt), [SDF-DCD](bullet4/SDF-DCD-MIT.txt), [Unitree G1](bullet4/Unitree-G1-BSD-3-Clause.txt) |
| Bullet 4 visualization | [Dear ImGui](bullet4/DearImGui-MIT.txt), [GLAD and Khronos](bullet4/glad-Khronos-MIT.txt), [X11](bullet4/optionalX11-MIT-OpenGroup.txt), [stb](bullet4/stb-MIT-Unlicense.txt), [tinyobjloader](bullet4/tinyobjloader-MIT.txt), [bullet_wavefront](bullet4/bullet_wavefront-BSD-2-Clause.txt) |
| TDS and robot data | [Apache 2.0](tds/Apache-2.0.txt), [Piper](tds/Piper.txt), [Unitree G1](tds/Unitree-G1.txt), [Laikago citation](tds/Laikago.txt) |
| TDS libraries | [TinyXML-2](tds/TinyXML2-Zlib.txt), [JSON for Modern C++](tds/nlohmann-json-MIT.txt), [Hedley](tds/Hedley-CC0.txt), [stb](tds/stb-MIT-Unlicense.txt), [tinyobjloader](tds/tinyobjloader-MIT.txt) |
| CppAD | [Distribution notice](tds/CppAD/COPYING), [EPL 2.0](tds/CppAD/epl-2.0.txt) |
| CppADCodeGen | [Distribution notice](tds/CppADCodeGen/COPYING), [EPL 1.0](tds/CppADCodeGen/epl-v10.txt), [GPL 3](tds/CppADCodeGen/gpl3.txt) |
| Eigen | [Upstream guide](tds/eigen3/COPYING.README), [MPL 2.0](tds/eigen3/COPYING.MPL2), [BSD](tds/eigen3/COPYING.BSD), [Apache](tds/eigen3/COPYING.APACHE), [GPL](tds/eigen3/COPYING.GPL), [LGPL](tds/eigen3/COPYING.LGPL), [MINPACK](tds/eigen3/COPYING.MINPACK) and [MINPACK copyright](tds/eigen3/CopyrightMINPACK.txt) |

## Accelerated projects

The quickstart links to two separate repositories. These copies document their
terms for readers who want to try them.

| Project | License and attribution |
|---|---|
| [mmp_mimickit](https://github.com/metamorphysics/mmp_mimickit) at `e067c66` | [Apache 2.0](projects/mmp_mimickit-LICENSE.txt) |
| [mmp_sgs_uwlab](https://github.com/metamorphysics/mmp_sgs_uwlab) at `184e8d4` | [BSD 3-Clause](projects/mmp_sgs_uwlab-LICENSE.txt) and [third-party notices](projects/mmp_sgs_uwlab-THIRD_PARTY.md) |
| [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass), used by both projects and optional in PPO builds | [BSD 3-Clause](projects/CUTLASS-BSD-3-Clause.txt) |
