# tds_bake for Python

**What happens if the wrist is heavier than your model predicts?** Bake one arm
and try 256 different inertial properties in parallel. Or start with one G1
humanoid, check the motion on CPU and run thousands of copies on CUDA.

[First batch](#run-64-humanoids-on-cpu) · [Contacts](#choose-a-contact-model) ·
[Newton](#cooperative-newton) · [WebGPU](#webgpu) · [External dynamics](#contacts-solved-by-another-engine) ·
[Piper experiment](#randomizing-inertial-properties) · [Checks](#source-tests)

## Choose a starting point

- **Python** — follow the [Metamorphysics Quickstart Guide](../../../docs/metamorphysics_quickstart_guide.md)
  and enable `MMP_BUILD_TDS=ON`. The [build](../CMakeLists.txt) needs
  [Tiny Differentiable Simulator](https://github.com/bulletphysics/tiny-differentiable-simulator) with `third_party/CppAD`
  and `third_party/CppADCodeGen` initialized. It also links Bullet 4's visualizer.
  The command prefix for an installed package is
  `python -m metamorphysics.tds_bake`. The shorter `tds_bake` in CLI help
  is the source package name.
- **C++/CUDA** — see [Bullet 4's native utility](https://github.com/bulletphysics/bullet4/blob/main/examples/tds_bake/README.md)
  for generating and running code without the Python runtime.
- **A coding agent** — ask it to use [the supplied definitions](examples.py)
  and record each choice.

> Compare g1_walk and g1_walk_body. Identify the links that can touch the
> ground and explain what changes after a fall. Check both on identical
> initial states and actions. Report contact counts, the first difference
> in motion and steady-state time per simulated second. Separate the first
> compilation from the timing.

## Run 64 humanoids on CPU

Use a writable working directory and a C++ compiler with OpenMP support.
`example` writes an editable description. `bake` uses the TDS generator to
trace the fixed world with CppADCodeGen, writes kernels and a layout, then
compiles the requested backend. The first build may take a while.

```bash
python -m metamorphysics.tds_bake schema
python -m metamorphysics.tds_bake example g1_stand > g1.json
python -m metamorphysics.tds_bake bake g1.json --backend openmp --precision float
python -m metamorphysics.tds_bake info g1.json
python -m metamorphysics.tds_bake bench g1.json --backend openmp --precision float --num-worlds 64 --frames 60
python -m metamorphysics.tds_bake list
```

Look for **eight foot contact points** and **six substeps**. A frame spans
6 × 1/360 s. Run this in the directory containing `g1.json` to check the
height after one simulated second.

```python
from metamorphysics import tds_bake

baked = tds_bake.bake("g1.json", backends=("openmp",))
batch = baked.batch(64, backend="openmp", precision="float")
for _ in range(60):
    batch.step()
state = batch.get("state")
base = state[:, baked.body("g1").base_position]
print(state.shape, base[0])
```

Expect a state shape of `(64, 99)` and a base height near 0.792 m. The base
starts at 0.993 m. Joint drives hold the standing pose as the feet land.
Change the batch size without regenerating the robot.

### CUDA and visualization

CUDA needs a compatible GPU, driver and NVRTC. Use `--backend serial` for
single-threaded CPU execution. For a GPU benchmark and two **interactive**
views, run the following commands. The viewer needs an OpenGL context.

```bash
python -m metamorphysics.tds_bake bench g1.json --backend cuda --precision float --num-worlds 4096 --frames 60
python -m metamorphysics.tds_bake view g1.json --backend cuda --num-worlds 64 --tiles-x 8 --tiles-y 8
python -m metamorphysics.tds_bake view g1.json --backend openmp --num-worlds 64 --mode scene --no-shadows
```

The tiled mode applies one camera to each world. In scene mode, Ctrl plus a
left, middle or right drag rotates, pans or zooms the shared view.
[The renderer](render.py) uses `metamorphysics.pytinyopengl3`. CUDA can write
poses directly into OpenGL instance buffers on the display GPU. Set
`TDS_BAKE_GL_INTEROP=0` to copy through the host if the devices differ.
For lighting, materials and images, see the [visualizer and path tracer](../../../docs/metamorphysics_quickstart_guide.md#visualizer-and-path-tracer).

### Read and write arrays

| Operation | Layout | Data movement |
|---|---|---|
| `batch.get("state")` | (worlds, coordinates) | NumPy copy, includes download on CUDA |
| `batch.set("control", values)` | One vector or (worlds, controls) | Uploads the selected values |
| `batch.array("state")` | (coordinates, worlds) | View of the host copy, use `download` and `upload` explicitly |
| `batch.torch("state")` | (coordinates, worlds) | Tensor sharing the kernel buffer on its device |

Use [BodyLayout](baked.py) to locate each robot's data. [Batch](batch.py)
exposes `array_names()`, `dim(name)` and `reset()`. CUDA steps return after
launch. Use the same stream in the consumer or add an explicit dependency.
Call `batch.synchronize()` before ending a timed interval.

### Models and cache

The CLI accepts a JSON path, [example name](examples.py) or a baked world
directory. The Python `bake` function accepts a JSON path, dictionary or
[World](world.py). Set `TDS_DATA_PATH` to additional directories containing URDFs.
[The baker](baking.py) caches traced worlds under
`~/.cache/metamorphysics/tds_bake` by default. The cooperative runtime caches
compiled code under `~/.cache/tds_bake/coop`. Set `TDS_BAKE_CACHE` **before
import** to choose a common root. Rebuild the extension and use a fresh cache
after changing native generator code. `bake --force` regenerates a traced world.

## Choose a contact model

| Path | What runs | When to choose it |
|---|---|---|
| `solver="tds"` | Generated dynamics and contact solve | Known geometry pairs and a fixed set of potential contacts |
| `solver="external"` | Generated dynamics, contact detection and response supplied by the caller | Coupling links to a general rigid-body world |
| `solver="slots"` | Generated step consuming caller-filled contact slots | Fixed contact capacity per link, optional loop closures |
| `tds_bake.coop` | Separate Newton kernels using a MuJoCo model | Many copies of a robot on a plane |

The traced TDS solver handles sphere–sphere, sphere–plane, capsule–plane,
box–plane, sphere–box, capsule–sphere and capsule–capsule pairs. It evaluates
a fixed number of candidate points even when the shapes are apart. Limit
`collision_links` and the `"with"` filters deliberately. A feet-only model
can be useful for upright motion but lets other links pass through the ground
after a fall. Consult [the world schema](world.py) and check warnings about
unsupported pairs.

## Cooperative Newton

[The cooperative runtime](coop/runtime.py) advances a robot against one plane
using soft contacts, pyramidal friction and a primal Newton solve. Install the
`coop` extra for MuJoCo and CUDA bindings. Try this complete test on CPU
with NumPy and a C++ compiler. A free base carries a hinged leg. Each
engine gets eight identical copies and the same initial state.

```python
import mujoco
import numpy as np
from metamorphysics.tds_bake.coop import model, runtime

robot = mujoco.MjModel.from_xml_string("""
<mujoco>
  <option timestep="0.002" integrator="implicitfast" cone="pyramidal"/>
  <worldbody>
    <geom type="plane" size="1 1 0.1" contype="0" conaffinity="1"/>
    <body pos="0 0 0.8">
      <freejoint/>
      <geom type="sphere" size="0.08" mass="1" conaffinity="0"/>
      <body pos="0 0 -0.1">
        <joint name="hip" axis="0 1 0" armature="0.02"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.04" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator><position joint="hip" kp="10" kv="1"/></actuator>
</mujoco>
""")
spec = model.from_mujoco(robot)
n = 8
for engine in ("general", "limbs"):
    stepper = runtime.CoopKernel(spec, device="cpu", engine=engine)
    q = np.repeat(robot.qpos0[:, None], n, axis=1).astype(np.float32)
    v = np.zeros((robot.nv, n), np.float32)
    u = np.zeros((robot.nu, n), np.float32)
    stepper.step(q, v, np.zeros_like(v), u, substeps=200)
    print(engine, q[2, 0])
```

Both engines gave a base height near 0.3885 m after 0.4 s. Try changing the
hip target in one column of `u` and verify that other worlds are unaffected.

**Array convention.** Use contiguous float32 arrays with one **column** per
world. Position, velocity, warm-start acceleration and control have
`nq`, `nv`, `nv` and `nu` rows respectively. Keep the same row stride.
MuJoCo stores quaternions in (w, x, y, z) order. [Array handling](coop/arrays.py)
accepts NumPy, PyTorch or Warp on CPU, and PyTorch, Warp or CuPy on CUDA.
On GPU, pass a device index and use arrays on that device. The default
stream follows the position array library. A step can participate in CUDA
graph capture after initialization.

| | General (`engine="general"`) | Limb (`engine="limbs"`) |
|---|---|---|
| GPU work per world | One warp | 1, 2, 4 or 8 lanes |
| Newton direction | Sparse factorization of M + JᵀDJ | Articulated-body passes on limbs combined at the trunk |
| Structure | Fixed or free root, hinge, slide and ball joints | Free root with chains of hinges and ball joints |
| Limits and contact | Hinge, slide and ball limits, supported geometries against a plane | Hinge limits, horizontal plane, zero margins and gaps, one contact material and at most 16 points per link |

Both engines handle sphere, capsule and box contact with the plane.
Self-collisions are outside this model. The [model adapter](coop/model.py)
selects position or motor actuators. Use `from_mujoco(m, actuators=[...])`
when a model offers multiple actuators for a degree of freedom. Drive a ball
joint with three axes and rotation-vector targets. Supply generalized forces
with `CoopKernel(..., forces=True)` and `step(..., force=values)` of shape
`(nv, worlds)`. See the [Newton Physics adapter](../../../newton_solver/README.md)
to use Newton's state, control and importers.

[The limb generator](coop/limbs.py) checks model restrictions. For C++,
`limbs.source(spec, lanes=1)` emits code for a CPU compiler. Use the default
lane selection for CUDA. Set `-DCOOP_STEP=g1_step` to give a model a unique
entry point when linking several. The implementation is in TDS's
`src/newton/limb_kernel.h` and `src/newton/newton_kernel.h`.

For context, measurements on an RTX 5090 gave 103 ns per general step per
world versus 11 ns for limbs on a 34-DOF humanoid (8,192 worlds, 16 contacts,
`fast_math=True`). On a 35-DOF G1 (16,384 worlds, 28 contacts) the corresponding
figures were 317 and 39 ns. These are per-world averages over large batches.

## WebGPU

[The WGSL exporter](wgsl.py) translates the subset of CUDA produced by
the traced generator. Generate a page that compares each stage with an OpenMP
reference. Replace `openmp` with `cuda` to use the CUDA reference.

```bash
python -m metamorphysics.tds_bake wgsl g1.json --out web/g1 --check --reference openmp
python -m http.server 8000 --bind 127.0.0.1 --directory web/g1
```

Open [check.html](http://127.0.0.1:8000/check.html) in a WebGPU browser.
The export writes shaders, `kernels_wgsl.json`, reference inputs and outputs,
and the test page. **The comparison runs in the browser.** Each segment has
one entry point, one invocation per world and 64 invocations per workgroup.
Dispatch segments in order. Bind arrays in manifest order after the uniform
`{num_worlds, stride, iterations, pad}`. The split solver's PGS loop alternates
between scratch and output. Compare numerically because devices can differ in
fused arithmetic, division and trigonometric functions.

For CUDA task code outside this subset use the
[agent-assisted WebGPU workflow](../../../docs/metamorphysics_quickstart_guide.md#run-in-a-web-browser), with separate checks
for task observations, rewards and policy outputs.

## Contacts solved by another engine

A world with `solver="external"` produces three dynamics kernels for coupling
to another engine. See [the integration helpers](../../../python/tds_coupling.py)
and [the external kernel tests](test_external_kernels.py).

| Kernel | Inputs | Output and use |
|---|---|---|
| `predict` | State, control | Joint velocities after a step without contact, including implicit PD |
| `articulation` | State, control | Mass factor M = LᵀDL and world motion axes for building contact Jacobians |
| `advance` | State, corrected velocity | Integrated state and link poses |

`BodyLayout` records `parent`, `factor_index`, `factor_offset` and `link_dofs`.
`Batch.stream` selects the CUDA stream. A standalone `batch.step()` in this
mode only predicts and advances. The host engine must supply the contact
response for a grasp or other interaction.

## Randomizing inertial properties

Use this experiment to test the wrist-mass question. The same fixed-base Piper
starts in a hovering pose in 256 worlds. Change the mass and center of mass of
`link6` independently in each world and measure the spread in state after one
frame. This short free-motion test deliberately omits contact.

```python
import numpy as np
from metamorphysics import tds_bake
from metamorphysics.tds_bake import examples

world = tds_bake.World("piper_mass", dt=1 / 240, substeps=4, solver="external")
world.add_urdf("arm", examples.PIPER_URDF, floating=False,
               joint_positions=examples.PIPER_HOVER_POSE,
               gains=examples.PIPER_GAINS, armature=0.01,
               inertia_inputs=[("link6", "mass_scale"), ("link6", "com_offset")])
baked = tds_bake.bake(world, backends=("openmp",))
batch = baked.batch(256, backend="openmp")
fields = baked.body("arm").inertia_inputs
params = np.tile(baked.default_params(), (256, 1))
rng = np.random.default_rng(42)
params[:, fields["link6", "mass_scale"]] = rng.uniform(0.9, 1.1, (256, 1))
params[:, fields["link6", "com_offset"]] = rng.uniform(-0.002, 0.002, (256, 3))
batch.set("params", params)
batch.step()
states = batch.get("state")
print(states.shape, np.max(np.ptp(states, axis=0)))
```

Expect a `(256, 16)` state array with nonzero variation. The last number is
a quick check across mixed state coordinates. For a measured robot, choose
a specific joint, align timestamps and compare position and velocity separately.

For the `tds` and `external` solvers, `mass_scale` scales mass and inertia
together, `inertia_scale` scales inertia alone and `com_offset` adds XYZ
in meters in the link frame. Both scales must be positive and default to
one. The offset defaults to zero. Field order determines parameter columns.
Declaring `inertia_inputs` changes the kernel signature. The slots solver
uses a separate `inertia_input` format for a single free rigid body.

## Source tests

Run these from the **Metamorphysics root** with the TDS bindings installed.
The test files live in the source tree, so the commands below enter
`bindings/tds` and use the local test module names.

```bash
cd bindings/tds
python -m unittest tds_bake.test_inertia_inputs tds_bake.test_external_kernels tds_bake.test_capsule_contacts
python -m unittest tds_bake.test_coop_ball_joints tds_bake.test_coop_arrays
```

The first group checks randomized parameters, contact geometry, link velocities
and the factorization against independent calculations. The second uses MuJoCo
to check both Newton engines, tests the NumPy interface and exercises available
PyTorch, Warp, CUDA graph and C++ paths.
