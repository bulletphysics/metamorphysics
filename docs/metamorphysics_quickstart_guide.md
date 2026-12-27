# Metamorphysics Quickstart Guide

[Paper](https://arxiv.org/abs/2612.29337) · [Example Browser](#start-with-the-example-browser) · [Install](#build-and-install) · [C++ guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md) · [Accelerated projects](#try-the-accelerated-projects)

Metamorphysics brings Bullet 4 and Tiny Differentiable Simulator (TDS) to
Python. Bullet 4 runs physics, PPO training and policy inference directly in
C++ and CUDA, with a multithreaded CPU backend. Use Python to build scenes,
control robots or connect a training workflow. The [native engine and PPO](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md#6-train-and-run-a-policy)
can also run independently of Python and PyTorch.

This early **4.0.0-alpha** release corresponds to Python package `4.0.0a0`.

## Start with the Example Browser

**Give your coding agent this task** from the Metamorphysics checkout.

> Read AGENTS.md, llms.txt and docs/metamorphysics_quickstart_guide.md. Check which Python and
> Metamorphysics build are active. Enable the browser if needed. Run
> Piper ImGui headlessly for 20 steps and report the scene name,
> body count and simulated time. If a display is available, open the window
> and leave it running. Show me how to switch to Python Wave Grid and where
> to change the wave amplitude in Python.

To follow along yourself, [install with the browser enabled](#build-and-install).
From the Metamorphysics root, run

```bash
python examples/python/example_browser_demo.py --sample "Piper ImGui" --viewer tiny
```

Watch the arm approach the cube. Right-drag the cube out of reach and
watch the gripper close. Use the wheel to zoom and **R** to reset.
Compare the commanded joint angles (`tgt`) with the measured ones (`act`).

Now choose **File → Examples → Metamorphysics (Python) → Python Wave Grid**.
Change **Amplitude** and watch the spheres move. Look at `define_params` and
`step` in [the Python launcher](../examples/python/example_browser_demo.py)
to see how a slider controls the scene.

**Why do the two browsers look alike?** The Python launcher imports
`b4_browser` and opens [Bullet 4's C++ Example Browser](https://github.com/bulletphysics/bullet4/tree/main/examples/browser).
Both launchers use the same Dear ImGui interface, camera controls, OpenGL
and TinyPathTracer renderers, and native examples. Python registers additional
scenes alongside the built-ins and can load [file and comparison plugins](../examples/README.md#open-a-scene-or-compare-engines).

### Choose your next experiment

| I want to… | Start here |
|---|---|
| Write my first simulation | [Drop a cube](#drop-a-cube) and [inspect or reset its state](#inspect-and-reset) |
| Control a robot | [Move two arms](#control-two-robot-arms), [connect bodies](#connect-two-bodies) and [reach a target](#reach-a-target) |
| Work with flexible objects | [Deformables and cloth](#deformables-and-cloth) |
| Observe a scene | [Cameras and rendering](#visualizer-and-path-tracer) and [collision queries](#collision-queries) |
| Test many actions | [Batched worlds](#run-four-experiments-at-once) and [policy training](#train-and-run-a-policy) |
| Run a demo in a tab | [WebAssembly and WebGPU](#run-in-a-web-browser) |
| Reproduce a result | [Build and install](#build-and-install), [verify the installation](#check-your-results) and [compare a prediction with a measurement](#compare-a-prediction-with-a-measurement) |

## Drop a cube

Where does a falling cube stop? The floor is at z = 0, but we measure
the cube at its center. A 10 cm cube resting flat on the floor should have
its center 5 cm above it. This example runs on a CPU without a display.

**Ask your agent** to predict the center height at 0.25, 0.50 and 1.00 s.
Have it run the script, report the three readings and explain when the cube
first touches the floor.

Save this as `drop.py` and run `python drop.py`. A **shape** describes the collision
geometry. A **body** gives it mass and a pose. Several bodies can reuse a shape.
Mass zero fixes the floor in place. The box constructor takes **half-extents**.

```python
import metamorphysics as mmp

world = mmp.World(device="cpu", max_bodies=4, max_pairs_per_body=16)
world.set_gravity([0, 0, -9.81])

plane = world.register_plane_shape(0, 0, 1, 0)
box = world.register_box_shape(0.05, 0.05, 0.05)
floor = world.add_body(0.0, [0, 0, 0], shape=plane)
cube = world.add_body(1.0, [0, 0, 1], shape=box)
world.finalize()

dt = 1 / 240
initial = world.get_body_states().copy()
for step in range(240):
    world.step(dt)
    if step in (59, 119, 239):
        z = world.get_body_states()[cube, 2]
        print(f"{(step + 1) * dt:.2f} s   z = {z:.4f} m")

assert abs(z - 0.05) < 0.005
```

A CPU run printed

```text
0.25 s   z = 0.6922 m
0.50 s   z = 0.0481 m
1.00 s   z = 0.0499 m
```

The first reading checks gravity. The second catches the contact response.
The last checks the size and floor height. Small solver differences are normal.

**Try one change.** Increase only the vertical half-extent from `0.05` to
`0.10`. Predict which assertion will fail, then change the expected height.
Return to the original cube for the next examples.

### What the calls do

| Call | Meaning |
|---|---|
| `World(device="cpu", ...)` | Create an independent simulation and reserve space for bodies and pairs. |
| `set_gravity([0, 0, -9.81])` | Apply downward acceleration in meters per second squared. |
| `register_box_shape(...)` | Define geometry once. Reuse the shape ID for other cubes of this size. |
| `add_body(...)` | Set mass and pose and return the body ID. Use that ID to select a row of state. |
| `finalize()` | Prepare the registered bodies for simulation. |
| `step(dt)` | Advance by `dt` seconds of simulated time, independently of display rate. |
| `get_body_states()` | Read the poses and velocities. Use `.copy()` to keep a snapshot. |

### Choose collision geometry

| Register with `world` | Geometry |
|---|---|
| `register_plane_shape(0, 0, 1, 0)` | Horizontal plane through the origin, normal pointing up |
| `register_box_shape(hx, hy, hz)` | Half-extents along the local axes |
| `register_sphere_shape(r)` | Radius `r` |
| `register_capsule_shape(r, h)` | Local Z segment of length `2h` with round ends, total length `2h + 2r` |
| `register_convex_hull_shape(vertices)` | Convex hull of a flat sequence of xyz coordinates |
| `register_concave_mesh_shape(vertices, indices)` | Static triangle mesh with flat vertex and index arrays |

This scene uses meters, kilograms, seconds and Z up. Each world has its own
shape and body IDs. Check `world.peak_counts()` when increasing scene size.
To try CUDA, switch the device to `"cuda"` in a [CUDA build](#cuda-viewer-and-robot-tools).

## Inspect and reset

Each row of `get_body_states()` contains 13 numbers. Positions occupy columns
0–2, quaternion (x, y, z, w) 3–6, linear velocity 7–9 and angular velocity 10–12.
The identity orientation is `[0, 0, 0, 1]`. Keep quaternions normalized. This
13-number format differs from the native in-memory layout.

Append this to the drop script to restore just the cube and give it a
horizontal velocity of 1 m/s.

```python
launch = initial[cube:cube + 1].copy()
launch[0, 7] = 1.0
world.set_body_states(launch, first=cube)
for _ in range(60):
    world.step(dt)
print("After launch", world.get_body_states()[cube, :3])
```

Expect x ≈ 0.25 m. For large CUDA batches, avoid copying all states to Python on
every step. Inspect `mmp.describe()` and [the bindings](../bindings/) before
sharing buffers with another library.

## Control two robot arms

A target angle is a command. The joint takes time to reach it. Give two
identical arms opposite commands, then compare their actual joint angles.

This example needs the [TDS](https://github.com/bulletphysics/tiny-differentiable-simulator) Piper assets. With a sibling TDS checkout, run
`export MMP_ROBOT_DATA="$PWD/../tiny-differentiable-simulator/data"` from the
Metamorphysics root. You can use the CPU installation for this example.

```python
import metamorphysics as mmp
from metamorphysics import robots

world = mmp.World(device="cpu", max_bodies=64, max_pairs_per_body=32)
world.set_gravity([0, 0, -9.81])
world.add_body(0, [0, 0, 0], shape=world.register_plane_shape(0, 0, 1, 0))
sim = robots.Coupling(world, frame_dt=1 / 60, substeps=4)
arms = sim.add_robots(robots.piper(), num_copies=2, spacing=1.5)
world.finalize()
sim.start()

print("Before", arms.q[:, 0])
arms.set_targets([[0.25], [-0.25]], joints=[0])
sim.step(60)
print("After", arms.q[:, 0])
```

`Coupling` connects joint-space control to the world. Call `start()` after
finalizing. One control frame advances four physics substeps. The two rows
of `arms.q` should move from zero toward +0.25 and −0.25 radians at joint 0.
Next try [Piper pick](../examples/python/piper_pick.py) or the
[articulated Newton example](../examples/python/articulated_primal_newton_demo.py).
For fixed robot topologies, [tds_bake](../bindings/tds/tds_bake/README.md) can
generate specialized dynamics kernels.

### Joints, links and drives

Append these lines to the arm example.

```python
print(arms.joint_names)
print(arms.joint_positions()[0], arms.qd[0])
print(arms.link_bodies()[0])
arms.reset()
sim.sync()
```

A joint connects two links. The group stores one row per robot. A link body
ID of −1 means it has no collision body. For floating bases, use
`joint_positions()` to skip the base position and quaternion. See
[robots.py](../python/robots.py) for `set_gains`, `set_velocities` and
`set_torques`. To inspect another model, call `robots.load_urdf(path)`, then
construct a `robots.Articulation(model, floating=False)` for a fixed base.
Check the mesh paths, joint order, effort limits and initial pose before
sending targets. A URDF alone does not supply a tuned controller.

### Compare a prediction with a measurement

In the [paper's Piper experiment](https://arxiv.org/pdf/2612.29337#page=3),
one observation seeded 4,096 simulated attempts to lift a gear. In a separate
half-speed replay the arm grasped twice, as the preview predicted. In another
trial a tray moved even though the model held it fixed. A discrepancy like
that can reveal a missing degree of freedom or a poor camera view.

**The hardware experiments and live robot twin are outside this release.**
Try the comparison in simulation using the two arms above.

> Save `arms.joint_positions().copy()` at each control frame. Repeat the
> same targets from the same initial state with different drive gains. Report
> the first joint and timestamp where the two traces differ by more than
> 0.01 rad. Which change in the controller explains that difference?

See sections III and VII-A and appendices E and F of the
[paper](https://arxiv.org/abs/2612.29337) for the physical setup.

## Connect two bodies

Start a new script. A distance constraint keeps the centers 0.5 m apart.
Try measuring the distance to the pivot over time as gravity swings the bob.

```python
import metamorphysics as mmp

world = mmp.World(device="cpu", max_bodies=4, max_pairs_per_body=16)
world.set_gravity([0, 0, -9.81])
ball = world.register_sphere_shape(0.04)
pivot = world.add_body(0, [0, 0, 1], shape=ball)
bob = world.add_body(1, [0.3, 0, 0.6], shape=ball)
joint = world.create_distance_constraint(pivot, bob, 0.5)
world.finalize()
for _ in range(60):
    world.step(1 / 240)
print(world.get_body_states()[bob, :3])
```

For hinges, sliders, fixed and point-to-point joints, inspect the
`create_*_constraint` methods. For a robot arm, see [joints, links and drives](#joints-links-and-drives).

## Deformables and cloth

How far will a soft pyramid sag under its own weight? A tetrahedral finite
element model (FEM) divides a volume into four-node elements. Pin the bottom
three nodes of a single element. Run the same experiment with two elastic laws.

```python
import numpy as np
import metamorphysics as mmp

def sag(corotated):
    w = mmp.World(device="cpu", max_bodies=8, max_pairs_per_body=16)
    w.set_gravity([0, 0, -9.81])
    x = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 2]], dtype=float)
    mesh = w.engine.DeformableMesh(x, [[0, 1, 2, 3]], mass=1.0)
    node = w.register_sphere_shape(0.04)
    first = w.num_bodies
    for i, (p, mass) in enumerate(zip(x, mesh.masses)):
        w.add_body(0.0 if i < 3 else mass, p, shape=node, fixed_rotation=True)
    w.finalize()
    batch = w.engine.DeformableBatch(w, [(first, mesh, 400., 600., 0.001, corotated)])
    for _ in range(120):
        batch.step(1 / 240)
        w.step(1 / 240)
    xyz = w.get_body_states()[:, :3]
    np.testing.assert_allclose(xyz[:3], x[:3], atol=1e-6)
    assert 1 < xyz[3, 2] < 2
    return 2 - xyz[3, 2]

print("Neo-Hookean", sag(False), "Corotational", sag(True))
```

After half a second we measured about **8.6 mm** of motion with Neo-Hookean FEM
and **13.3 mm** with corotational FEM. This is a sample during motion. Change
the time step or stiffness and measure again. The batch record gives the first
body, rest mesh, Lamé parameters μ and λ, damping and a corotational switch.
The material solve changes velocities before world contacts and integration.

For a grasp with many tetrahedra see the [sponge task](../examples/python/sponge/README.md).
Cloth is a surface problem. Explore the [cloth bindings](../bindings/cloth_bindings.cpp)
and the [solver notes](architecture.md#deformable-materials) for the distinction.
The sponge also has a 24-mode reduced model. Try `--fem reduced` for faster
rollouts. Keep the gripper trajectory, initial pose and time step fixed.
Compare how far the sponge bends and whether it stays in the grasp, then
compare step times.

Use **File → Examples → Deformables → Piper Deformable Grasp** to switch
between **Soft Cube (FEM)**, **Reduced Cube (Modal)** and **Soft Cloth**.
Keep **Grip Force** fixed and watch the object height over a pickup cycle.

```bash
python examples/python/example_browser_demo.py --sample "Piper Deformable Grasp" --headless --steps 15
python examples/python/example_browser_demo.py --sample "Piper Deformable Grasp" --viewer tiny
```

Headless mode uses offline sample settings. Native samples run on the backend
compiled into `b4_browser`. For the original meshes and mode files, set
`BULLET3_DATA` to a Bullet 3 data directory.

## Visualizer and path tracer

A physics step updates the bodies. A frame draws their current poses.
Try the [Python scene from the introduction](#start-with-the-example-browser)
without a window, then compare OpenGL and the path tracer on supported hardware.

```bash
python examples/python/example_browser_demo.py --cpu --sample "Python Wave Grid" --headless --steps 5
python examples/python/example_browser_demo.py --cpu --sample "Python Wave Grid" --viewer tiny
python examples/python/example_browser_demo.py --sample "Python Wave Grid" --viewer pathtracer
```

The browser imports `b4_browser` with `MMP_BUILD_BROWSER=ON`. Lower-level
`metamorphysics.pytinyopengl3` and `metamorphysics.pytinypathtracer` bindings
come through [bindings/tds](../bindings/tds/) when their native targets are enabled.
See the [example catalog](../examples/README.md) for rendering and asset requirements.

### Draw your own world

Append this to the [original `drop.py`](#drop-a-cube) with the browser bindings installed.
The viewer resets the cube and shows four physics steps per frame. Collision shapes
and graphics instances have separate IDs. Copy the body transform to its graphics
instance and commit the changes once per frame.

```python
import b4_browser as b4

class Drop:
    def setup(self, ctx):
        world.set_body_states(initial)
        ctx.body_count = world.num_bodies
        scene = ctx.scene
        scene.add_marble_floor(3, 1, 0.1, 2)
        mesh = scene.register_box(0.05, 0.05, 0.05)
        self.visual = scene.add_instance(
            mesh, b4.Vec3(0, 0, 1), b4.Quat(), b4.Vec3(0.9, 0.3, 0.1))
        scene.set_camera(b4.Vec3(0, 0, 0.45), 2.0, 35, -20, 2)
        scene.commit_transforms()

    def step(self, ctx, frame_dt):
        for _ in range(4):
            world.step(dt)
        row = world.get_body_states()[cube]
        ctx.scene.set_transform(self.visual, b4.Vec3(*row[:3]), b4.Quat(*row[3:7]))
        ctx.scene.commit_transforms()
        ctx.status_text = f"z = {row[2]:.4f} m"

browser = b4.ExampleBrowser()
browser.add_example("Guide", "Drop", "Falling cube", Drop)
options = b4.BrowserOptions()
options.start_sample = "Drop"
options.headless = True
options.steps = 60
browser.run(options)
```

The 60-frame headless run should finish near 0.05 m. For an interactive window
set `options.headless = False` and `options.steps = -1`. To start in the
path tracer set `options.auto_path_tracer = False` and
`options.path_tracer = True` **before** calling `run`. The camera arguments
are target, distance, yaw and pitch in degrees, and up axis (2 for Z, 1 for Y).
Use the same up axis as your gravity convention.

### Pick a renderer and save an image

- **OpenGL** (`--viewer tiny`) is useful for inspecting motion. **TinyPathTracer**
  (`--viewer pathtracer`) shows lighting and materials on supported hardware.
  The browser's **P** key switches renderers. **T** toggles automatic resolution.
  `--viewer auto` benchmarks the scene to choose a renderer.
- A screenshot needs a rendering context. Omit `--headless`. For a controlled
  comparison, use the same camera and frame count. Change only the renderer.
- [render_boxes.py](../examples/python/render_boxes.py) shows the lower-level
  camera and instance buffer API. This example uses Y up. Its
  `--pathtracer-scale 0.5` halves each traced image dimension.

```bash
python examples/python/example_browser_demo.py --sample "Python Wave Grid" --viewer tiny --steps 60 --screenshot wave.png
python examples/python/render_boxes.py 3 4 3 --viewer pathtracer --pathtracer-scale 0.5 --steps 60 --screenshot boxes.png
```

### Read pixels without opening a window

With the CUDA path tracer in a TDS-enabled build, render an image in memory.
This example has no window or display connection. The returned array has
shape `(480, 640, 4)` and type `uint8`. Each pixel contains red, green, blue
and alpha. Reading pixels waits for rendering to finish.

```python
from metamorphysics import pytinypathtracer as tracer

app = tracer.TinyHeadlessApp(640, 480, cuda_device=0)
renderer = app.renderer
vec = tracer.TinyVector3f
shape = renderer.register_unit_sphere()
renderer.register_graphics_instance(
    shape, vec(0, 0, 0), tracer.TinyQuaternionf(0, 0, 0, 1),
    vec(0.2, 0.6, 1), vec(1, 1, 1))
camera = tracer.TinyCamera()
camera.set_camera_distance(1.3)
renderer.set_camera(camera)
renderer.update_camera(2)
for _ in range(16):
    renderer.render_scene()
rgba = renderer.path_tracer.read_pixels()
print(rgba.shape, rgba.dtype)
```

To inspect a saved scene, run
`python examples/python/example_browser_demo.py --b4 scene.b4`. See
[scene I/O](../examples/python/b4_io/) for import, replay and LeRobot export.

## Collision queries

Run this just after the 240 steps in [Drop a cube](#drop-a-cube), before resetting the cube. A ray from above should hit the top face around
z = 0.10 m with an upward normal. Explicitly refresh the collision data to inspect
the current poses. A broadphase pair is a candidate. A contact manifold groups
contact points for a pair.

```python
hit = world.raycast([0, 0, 2], [0, 0, -1])
assert hit is not None and hit["body"] == cube
print("Top of the cube", hit["point"])
print("Surface normal", hit["normal"])

world.compute_aabbs()
world.compute_overlapping_pairs()
world.compute_contacts()
print("Pairs", world.num_pairs, "Contact manifolds", world.num_contacts)
```

## Reach a target

Forward kinematics tells you where a link is for a given joint configuration.
Inverse kinematics (IK) finds a configuration that can reach a target. Append
this to [the two-arm example](#control-two-robot-arms). Move each wrist target up 1 cm.
Each arm's origin converts the link position to world coordinates.

```python
import numpy as np

wrist = arms.articulation.link_names.index("link6")
goals = np.array([arms.articulation.link_poses(q)[wrist, :3] for q in arms.q])
goals += arms.origins
goals[:, 2] += 0.01
solution, info = world.solve_robot_ik(
    arms.index, links=np.array([wrist], dtype=np.int32),
    positions=goals[:, None, :], method="dls",
    max_iterations=20, damping=0.02, clamp=True)
print("Status and residual", info[:, 1:3])
assert np.all(info[:, 2] < 0.001)
```

The damped least-squares solve returns candidate joint configurations and
diagnostics. Inspect status and residual before setting targets. A geometric
solution still needs a reachable, collision-free path. For dynamics, explore
`world.compute_robot_dynamics` and the
[Jacobian and mass matrix APIs](pybullet_metamorphysics_migration_guide.md#7-inverse-dynamics-and-kinematics).

## Run four experiments at once

> Extend the drop test to four spheres at identical x and y. Give each a separate
> world ID and share one floor. Check every final height, then put them in one
> world and explain what changes.

Distinct nonnegative world IDs isolate bodies. ID `-1` shares the plane across
worlds. The arrays below contain masses, positions, unit quaternions, shape IDs
and friction coefficients, in that order.

```python
import numpy as np
import metamorphysics as mmp

n = 4
world = mmp.World(device="cpu", max_bodies=n + 1, max_pairs_per_body=16)
world.set_gravity([0, 0, -9.81])
plane = world.register_plane_shape(0, 0, 1, 0)
world.add_body(0, [0, 0, 0], shape=plane)
sphere = world.register_sphere_shape(0.05)

positions = np.zeros((n, 3), dtype=np.float32)
positions[:, 2] = [0.25, 0.50, 0.75, 1.00]
first = world.add_bodies(
    np.ones(n, dtype=np.float32),
    positions,
    np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (n, 1)),
    np.full(n, sphere, dtype=np.int32),
    np.full(n, 0.7, dtype=np.float32),
)
world.set_body_worlds(np.array([-1, 0, 1, 2, 3], dtype=np.int32))
world.finalize()
for _ in range(240):
    world.step(1 / 240)
heights = world.get_body_states()[first:first + n, 2]
print(heights)
assert np.allclose(heights, 0.05, atol=0.005, rtol=0)
```

All four heights should be close to 0.05 m. This is a useful check before
scaling to thousands of environments.

### Bake one model, run 64 humanoids

For repeated simulations with the same robot topology, TDS can generate a
program specialized to your model. With the TDS bindings and an OpenMP
compiler, run the following in a writable directory.

```bash
python -m metamorphysics.tds_bake example g1_stand > g1.json
python -m metamorphysics.tds_bake bench g1.json --backend openmp --precision float --num-worlds 64 --frames 60
```

Change the batch size without changing the robot. The
[baker walkthrough](../bindings/tds/tds_bake/README.md#run-64-humanoids-on-cpu)
shows how to read the state in Python and display a grid. Next try
[256 arms with different inertias](../bindings/tds/tds_bake/README.md#randomizing-inertial-properties)
or [cooperative Newton](../bindings/tds/tds_bake/README.md#cooperative-newton).

## Train and run a policy

**Start in the Example Browser.** With native PPO enabled, select
**Robotics → CartPole**. Watch a pretrained policy, then choose **Train Policy**
to compare checkpoints as the agent learns. The [native C++ and CUDA exercise](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md#6-train-and-run-a-policy)
works independently of Python and includes a CPU training test.

### Train through Python

Start with a problem where you know the answer. The policy sees a number x and
should output x. Each episode lasts one decision. The reward is 1 minus squared
error. This isolates the learner before you connect a physics environment.

Use a CUDA build with `metamorphysics.ppo` and CUDA-enabled PyTorch. PyTorch
owns the buffers here. Bullet 4's native PPO implementation trains the network
and runs inference. Keep tensors alive, use the padded strides from `dims` and
pass the same CUDA stream to every operation.

```python
import torch
from metamorphysics import ppo

torch.manual_seed(7)
n = 256
cfg = ppo.Config(actor_hidden=(32, 32), critic_hidden=(32, 32),
                 num_steps_per_env=8, num_learning_epochs=3, num_mini_batches=4,
                 learning_rate=0.003, obs_norm_mode="off", init_std=0.5,
                 epi=False, streams=1, gemm_api=1)
dims = ppo.dims(1, 0, 1)  # One observation, shared critic input, one action
obs = torch.zeros((n, dims["obs_row"]), device="cuda")
actions = torch.zeros((n, dims["act_row"]), device="cuda")
reward = torch.zeros(n, device="cuda")
done = torch.ones(n, dtype=torch.uint8, device="cuda")
timeout = torch.zeros_like(done)
stream = torch.cuda.current_stream().cuda_stream
agent = ppo.MMPPPO(n, 1, 0, 1, cfg, 7, obs.data_ptr(), reward.data_ptr(),
                   done.data_ptr(), timeout.data_ptr(), actions.data_ptr())

def error():
    agent.set_mode(deterministic=True, update_norm=False)
    obs[:, 0] = torch.linspace(-1, 1, n, device="cuda")
    agent.act(0, stream)
    return (actions[:, 0] - obs[:, 0]).abs().mean().item()

print("Before", error())
agent.set_mode(deterministic=False, update_norm=True)
obs[:, 0].uniform_(-1, 1)
for _ in range(30):
    agent.begin_iter(stream)
    for t in range(cfg.num_steps_per_env):
        agent.act(t, stream)
        reward.copy_(1 - (actions[:, 0] - obs[:, 0]).square())
        obs[:, 0].uniform_(-1, 1)
        agent.process(t, stream)
    agent.returns(stream)
    agent.update(stream)
print("After", error())
```

On one run the mean absolute error fell from 0.53 to 0.008. Compare the trend.
For a robot, replace the reward and observation lines with a physics step,
measurements, episode flags and resets. For evaluation, use the action mean and
freeze normalization as in `error()`. See the [PPO wrapper](../mmp_ppo/README.md)
for checkpoints and export. Before scoring an exported policy, check that
its network dimensions, observation normalization and action scaling match
training. Run a fixed observation through both versions and compare actions.

> Use the [stock-first recipe](../skills/mmp-fast-rl/references/08_stock_first_then_specialize.md).
> Evaluate the original policy in both simulators. Then vary one axis at a time
> — physics fidelity, network size or task difficulty. Compare equal sample
> budgets and evaluate every exported policy in the source simulator. Include
> wall time, seeds, returns, failure cases and any change in motion quality.

### Try the accelerated projects

These two projects have their own builds and require an NVIDIA GPU and CUDA.
Follow the setup instructions in the linked repository, then run the commands
from that project's root.

- **[mmp_mimickit](https://github.com/metamorphysics/mmp_mimickit)** trains
  humanoid policies for motion imitation. For the spin kick, generate the
  reference motion with `python tools/gen_spinkick_tables.py` in MimicKit's
  environment. Run `python train_deepmimic.py` to train on the GPU, then use
  `python tools/eval_deepmimic.py runs/deepmimic.npz` back in MimicKit's
  environment to score the policy.
- **[mmp_sgs_uwlab](https://github.com/metamorphysics/mmp_sgs_uwlab)** trains
  a UR7e arm to pick up an M16 nut and thread it onto a bolt. On Linux, run
  `build/play` to watch the trained policy or `build/play --episodes 2048`
  to measure its success rate headlessly. Both work without installing UW Lab.
  The repository also explains how to evaluate the policy in UW Lab.

## Run in a web browser

The desktop Example Browser and a web browser are two ways to run these
examples. C++ CPU code compiles to WebAssembly. CUDA tasks can be ported
kernel by kernel to WGSL for WebGPU. Rendering has its own backend. For
example, [TinyPathTracer on Apple hardware](https://github.com/bulletphysics/bullet4/tree/main/examples/visualizer/metal)
uses Metal in the native viewer.

Try a hand reorienting a cube. Then ask the browser to run a whole grid of
hands. The page can use the CPU or GPU for physics independently of the renderer.

### Run the examples locally

From the Metamorphysics root serve the static files over HTTP on localhost.
The simulation runs in the tab. Stop the server with Ctrl+C.

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

| Open | What runs |
|---|---|
| [One Wuji hand](http://127.0.0.1:8000/wuji/preview.html?physics=cpu&render=webgl2) | WebAssembly simulation and policy with WebGL 2 rendering |
| [Sixteen hands](http://127.0.0.1:8000/wuji/preview.html?physics=webgpu&hands=16&render=webgl2) | WebGPU physics and inference. Keep the renderer fixed for comparison. |
| [MicroDuck](http://127.0.0.1:8000/microduck/) | WebAssembly physics. The optional WebGPU path tracer changes rendering. |

For [CartPole training](../examples/webgpu_rl/index.html), serve the example
separately and open [the training page](http://127.0.0.1:8001/).

```bash
python3 -m http.server 8001 --bind 127.0.0.1 --directory examples/webgpu_rl
```

Here WebGPU runs rollout, advantage estimation, PPO gradients and Adam.
Check which backend the page selected. It also has a JavaScript fallback.

### C++ to WebAssembly

The [Bullet 4 Example Browser](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md#run-in-a-web-browser)
builds with Emscripten. It combines the CPU engine, native CPU PPO,
WebGL 2 and Dear ImGui. Use it to share an interactive C++ example.
Keep the generated HTML, JavaScript, Wasm and data files together.

### CUDA to WebGPU with a coding agent

The [Wuji implementation](wuji/wuji_gpu.js) combines
[generated dynamics](wuji/wgsl/) and [translated task kernels](wuji/gpu/).
The browser dispatches WGSL compute shaders. The baker handles supported
dynamics expressions. For custom CUDA code the agent translates the operations
and the host dispatch logic, then checks them against a native reference.

> Start with one CUDA task kernel and a captured input. Write down array shapes,
> element strides, workgroup size, barriers and in-place updates. Port it to
> WGSL. Compare each output with the reference for one world, a partial
> workgroup and a batch. Report the first failing index, maximum absolute and
> relative error and non-finite values. Check contact order, actor outputs and
> reset flags before timing a full episode.

With the TDS bindings installed, generate a G1 shader test and reference data.
This example uses the OpenMP CPU path to compute expected values.

```bash
python -m metamorphysics.tds_bake wgsl g1_stand --out build/web/g1 --check --reference openmp
python3 -m http.server 8002 --bind 127.0.0.1 --directory build/web/g1
```

Open [check.html](http://127.0.0.1:8002/check.html) in a WebGPU-capable browser
to run the comparisons. Generating the reference files completes only the native
half of the test. See [tds_bake](../bindings/tds/tds_bake/README.md) for options.

If a GPU example fails, check WebGPU availability, the adapter's storage-buffer
limits and the console. The Wuji GPU path needs at least nine storage buffers
per shader stage. Use the one-hand CPU link to isolate a GPU-specific issue.

## Build and install

If Metamorphysics is already installed, [check the active module](#check-your-results)
before rebuilding. The CPU examples use Bullet 4. The desktop Example Browser uses OpenGL. TDS supplies robot assets, articulated dynamics and kernel
generation. You can use the browser without TDS.

### From source on CPU

Use a POSIX shell, Git, Python 3.12 with `venv`, a C++17 compiler and
your platform's window and OpenGL development libraries. Keep Bullet 4 and
Metamorphysics in sibling directories. Skip any clones you already have.

```bash
git clone https://github.com/bulletphysics/bullet4.git
git clone https://github.com/bulletphysics/metamorphysics.git
cd metamorphysics
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
CMAKE_ARGS="-DB4_DIR=$PWD/../bullet4 -DB4_CPU=ON -DB4_CROSS_PLATFORM_DETERMINISTIC=ON -DMMP_BUILD_TDS=OFF -DMMP_BUILD_BROWSER=ON" \
  python -m pip install --no-build-isolation -e . -C build-dir=build/quick-browser
python -I tests/smoke.py
python examples/python/example_browser_demo.py --sample "Piper ImGui" --viewer tiny --headless --steps 20
```

Look for a resting height near 0.05 m and a Piper simulation time near 0.33 s.
Omit `--headless --steps 20` to [open the browser](#start-with-the-example-browser).

**Without a viewer**, set `-DMMP_BUILD_BROWSER=OFF`, use `build/quick-cpu`
and skip the browser command. This option needs no window libraries.
Keep separate build directories for different backends. The last editable
install selects the build for the active Python environment.

### CUDA, viewer and robot tools

For the full setup, use a CUDA toolkit with a compatible host compiler, an NVIDIA
GPU and your platform's OpenGL/window development libraries. From the Metamorphysics
root in the activated environment, add TDS and the optional dependencies.

```bash
git clone https://github.com/bulletphysics/tiny-differentiable-simulator.git ../tiny-differentiable-simulator
git -C ../tiny-differentiable-simulator submodule update --init third_party/CppAD third_party/CppADCodeGen
CMAKE_ARGS="-DB4_DIR=$PWD/../bullet4 -DMMP_TDS_DIR=$PWD/../tiny-differentiable-simulator -DB4_CPU=OFF -DMMP_BUILD_TDS=ON -DMMP_BUILD_BROWSER=ON -DMMP_BUILD_PPO=ON" \
  python -m pip install --no-build-isolation -e '.[rl,coop,demos]' -C build-dir=build/quick-cuda
python -m metamorphysics.cli --describe
python -I -m pytest -q tests/test_metamorphysics.py tests/test_primal_newton.py
```

The normal CUDA build also provides a CPU engine.
If your checkouts live elsewhere, set the CMake paths `B4_DIR` and `MMP_TDS_DIR`.
An undefined symbol in a native library is a reason to check the printed paths,
rebuild matching revisions in a clean directory and restart the interpreter.

## Check your results

Ask your agent to record the interpreter, module path, device, time step
and source revisions before comparing two runs. Start in the Metamorphysics
root with the intended environment active.

```bash
python -I -m metamorphysics.cli --describe --json
python -I -c "import metamorphysics as m; print(m.__file__); help(m.NativeWorld.add_body)"
git rev-parse HEAD
git -C ../bullet4 rev-parse HEAD
```

For a TDS checkout also run `git -C ../tiny-differentiable-simulator rev-parse HEAD`.
Check the reported backends and native layouts. Run `python -I tests/smoke.py`
from outside the build directory so a local extension cannot shadow the install.

| What to compare | Check |
|---|---|
| [Drop](#drop-a-cube) and [ray](#collision-queries) | The center rests near 5 cm and a ray from above meets the top near 10 cm. |
| [Robot drives](#control-two-robot-arms) | The two first joints move in opposite directions. |
| [Batched worlds](#run-four-experiments-at-once) | All four spheres settle at the same height despite different starts. |
| [Soft bodies](#deformables-and-cloth) | The pinned nodes stay fixed while the free node moves. |
| [Rendering](#pick-a-renderer-and-save-an-image) | Check a saved frame with the same camera and step count in each renderer. |
| [Learning](#train-and-run-a-policy) | Record the seed, hardware, number of transitions, training time and end-to-end time. Evaluate in the original task. |

Repeat applicable checks on CUDA with matched inputs. For the optional
[TDS kernels](../bindings/tds/tds_bake/README.md) and
[Newton adapter](../newton_solver/README.md), use the tests in their guides.

### Matching Bullet 4 and Python versions

Check `bullet4_version` and `version` in the CLI output. The release number
comes from [`bullet4/VERSION`](https://github.com/bulletphysics/bullet4/blob/main/VERSION).
Metamorphysics uses the matching Python spelling in [`VERSION`](../VERSION)
and [`pyproject.toml`](../pyproject.toml). CMake checks that they agree.

For a release change, follow the
[versioning guide](https://github.com/bulletphysics/bullet4/blob/main/AGENTS.md#versioning-lockstep-with-metamorphysics)
and update both repositories together, including Bullet 4's
[`scalar.h`](https://github.com/bulletphysics/bullet4/blob/main/src/bullet4/common/scalar.h).

### Give your agent a follow-up task

| Your question | Give the agent | Ask it to produce |
|---|---|---|
| What does this installation support? | [Agent index](../llms.txt), [project instructions](../AGENTS.md) | Module path, available backends and live method signatures |
| How can I compare two simulations? | [Piper comparison](#compare-a-prediction-with-a-measurement) | Two simulated Piper traces and their first divergence |
| How do I build a task? | [Python sample catalog](../examples/README.md) | A minimal change to the closest example and a headless check |
| How did another project port this task? | [Rosetta Stones](../recipes/README.md) | A mapping between the original and ported tasks, including known differences |
| How do I speed up training? | [mmp-fast-rl skill](../skills/mmp-fast-rl/SKILL.md) | A baseline, parity probes, timing and evaluation in the original simulator |
| How do I embed the engine or train in C++? | [Bullet 4 Quickstart Guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md) | A buildable CMake target and CPU or CUDA test |

Explore [more prompts](../skills/prompts/researcher_prompts.md) for specific tasks.
A **recipe** gives you steps to repeat. A **Rosetta Stone** follows one task across
implementations, so you can see what changed and how the result was checked.
A **skill** tells the agent how to do the work. Point it at the linked file directly
or use `$mmp-fast-rl` if your agent has discovered the skill.

> Read recipes/mimickit.md and skills/mmp-fast-rl/SKILL.md. For my task,
> trace one reset and one step. Map joints, units, observation columns, action
> scaling, rewards, termination and timeout handling. Adapt the parity probe
> template. Report the first disagreement on fixed inputs before optimizing.

## Further reading

- [Algorithms and architecture](architecture.md) maps each stage to source and tests.
- [Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](https://arxiv.org/abs/2612.29337).
- [PyBullet migration guide](pybullet_metamorphysics_migration_guide.md) for existing PyBullet projects.
- [Newton integration](../newton_solver/README.md) for Newton scenes and controls.
- [More agent prompts](../skills/prompts/researcher_prompts.md) and the [sample catalog](../examples/README.md) for follow-up experiments.
- [Licenses and notices](../LICENSES/README.md) for the included assets and separate projects.

If you use Metamorphysics, Bullet 4, or one of the optimization repositories
in your research, please cite the Metamorphysics paper above.
