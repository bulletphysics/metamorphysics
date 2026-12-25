# PyBullet → Metamorphysics migration guide

Port one small experiment first. Keep the same units, initial pose, time step
and control rate, then check the first contact and the final state. Once the
single experiment agrees within your tolerances, run a batch.

New to both engines? Begin with the [Metamorphysics Quickstart Guide](metamorphysics_quickstart_guide.md).
This cross-reference follows the topics in the
[PyBullet Quickstart Guide](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstartguide.pdf)
by Erwin Coumans and Yunfei Bai. It uses the native Metamorphysics Python API.

> **Prompt for a coding agent** — Read AGENTS.md and this migration guide.
> List every PyBullet call in my script. Check the installed Metamorphysics
> methods and identify any gaps. Keep the original script as a reference.
> Port one scene to CPU, replay the same controls and report the first
> mismatch in poses, contacts or rewards. Show the commands and measurements.

[World and state](#2-hello-world) · [Robots](#3-controlling-a-robot) ·
[Deformables](#4-deformables-and-cloth) · [Rendering](#5-synthetic-camera-rendering) ·
[Queries](#6-collision-detection-queries) · [Dynamics and IK](#7-inverse-dynamics-and-kinematics) ·
[RL](#8-reinforcement-learning) · [Build](#12-build-and-install)

## 1. Introduction

| Where to look | What lives there |
|---|---|
| [Bullet 4](https://github.com/bulletphysics/bullet4) | CPU and CUDA physics, native PPO training and inference, Example Browser, OpenGL and TinyPathTracer. |
| [Tiny Differentiable Simulator](https://github.com/bulletphysics/tiny-differentiable-simulator) | Articulated dynamics, code generation and cooperative Newton kernels. |
| [Metamorphysics](../README.md) | Python bindings, robot helpers, `metamorphysics.tds_bake`, CUDA PPO wrapper, examples and recipes. |

The [architecture guide](architecture.md) describes how the pieces work together.
The [Real2Sim2Real guide](metamorphysics_quickstart_guide.md#compare-a-prediction-with-a-measurement) shows how the research team used a
calibrated simulation alongside a physical robot to compare predictions with
measurements.

**Check the binding before planning a port.** Bullet 4's Box3D, Jolt and PEEL
comparison work added native features including sensor events, shape casts,
gear and rack-and-pinion joints, D6 limits and swing/twist drives. The Python
`World` exposes a subset. For example, it provides batched rays and five rigid
constraint constructors. Inspect the installed signatures with
`help(mmp.NativeWorld)`. For C++ features see the
[Bullet 4 Quickstart Guide](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md).

## 2. Hello world

### `connect`, `disconnect`, `bullet_client`, `setGravity`

Replace the physics connection with a local `World`. Each world owns its
backend and buffers. Windows are optional. The following complete example
also covers `createCollisionShape`, `createMultiBody`, `stepSimulation`
and `getBasePositionAndOrientation`. Later snippets refer to this world as `w`.

```python
import numpy as np
import metamorphysics as mmp

w = mmp.World(device="cpu", max_bodies=16, max_pairs_per_body=32)
w.set_solver("pgs")
w.set_gravity([0, 0, -9.81])
plane = w.register_plane_shape(0, 0, 1, 0)
box = w.register_box_shape(0.05, 0.05, 0.05)
floor = w.add_body(0, [0, 0, 0], shape=plane)
cube = w.add_body(1, [0, 0, 1], shape=box, friction=0.8)
w.finalize()

dt = 1 / 240
for _ in range(240):
    w.step(dt)
state = w.get_body_states()
position, orientation = state[cube, :3], state[cube, 3:7]
print(position, orientation)
assert abs(position[2] - 0.05) < 0.005
```

- **DIRECT / GUI** — Physics runs in-process in either case. Choose a viewer
  separately. Release references to the world and its dependents when done.
- **Device** — Use `device="cuda:0"` in a CUDA build or `device=[0, 1]` to
  spatially partition a supported scene across GPUs. A split uses multiple
  devices for one simulation. Independent environments use collision world
  IDs as described in [section 6](#6-collision-detection-queries).
- **Migration** — Check `w.cannot_move` before `w.to("cuda")` or `w.to("cpu")`.
  A result of `None` means the world supports a move. The destination backend
  must be available. Reacquire raw pointers and rebuild device-specific
  objects after moving. Use `w.on_move(callback)` to rebind external arrays.
  See [world_frontend.py](../bindings/world_frontend.py) for restrictions.

### `loadURDF`, `loadSDF`, `loadMJCF`

| Source | Migration path |
|---|---|
| Robot URDF | `model = robots.load_urdf(path)` returns a `RobotModel`. Construct `robots.Articulation(model, floating=False)` for a fixed base, then add it to a `robots.Coupling`. See [section 3](#3-controlling-a-robot). |
| Fixed robot topology for generated kernels | Use `metamorphysics.tds_bake.World.add_urdf`. See the [baker guide](../bindings/tds/tds_bake/README.md) and the [external articulation bridge](../python/tds_coupling.py). |
| MuJoCo XML or URDF scene | The [example importers](../examples/python/b4_io/importers.py) convert scene data for the viewer. Check motors, constraints and collision semantics separately when porting dynamics. |
| Gazebo SDF XML | Supply a scene translator or recreate the shapes and bodies. The `SdfCollider` API is for signed distance fields, a different use of the acronym. |

### `saveState`, `restoreState`, `saveBullet`

Save the arrays needed to continue the simulation. This example restores a
rigid scene with the same body ordering and solver configuration.

```python
bodies = w.get_body_states().copy()
warm = w.get_warm_starts()
w.step(dt)
w.set_body_states(bodies)
w.set_warm_starts(warm)
```

Warm starts include contact caches and joint data. Restore them only with
matching topology. For robots, also save the joint state, controls and trajectory
clock as applicable. Capture task state and random generator state for RL.
Compare trajectories within a tolerance appropriate to the solver and backend.
For scene files and replay, see the [`.b4` helpers](../examples/python/b4_io/).
Legacy `.bullet` files need conversion.

### `createCollisionShape`, `createVisualShape`, `createMultiBody`

Register shapes during setup and reuse the returned handles when adding bodies.
Give each visual instance a separate handle in your renderer.

| Python call | Geometry |
|---|---|
| `w.register_box_shape(hx, hy, hz)` | Half-extents along each axis. |
| `w.register_sphere_shape(radius)` | Radius. |
| `w.register_capsule_shape(radius, half_height)` | Local Z axis. The segment between cap centers has length `2 * half_height`. |
| `w.register_plane_shape(nx, ny, nz, constant)` | Plane normal and constant. |
| `w.register_convex_hull_shape(vertices)` | Flat sequence of XYZ positions. |
| `w.register_concave_mesh_shape(vertices, indices)` | Flat XYZ and triangle index arrays. Use a static body of mass zero. |
| `w.register_compound_shape(children)` | Each child is a tuple of shape handle, local position and XYZW quaternion. |

For a batch, `w.add_bodies(masses, positions, orientations, shapes, frictions)`
returns the first body ID. Provide one row per body, XYZ positions, XYZW
orientations, `int32` shape handles and `float32` values for the other arrays.
The single-body `add_body` also accepts `linear_velocity`, `angular_velocity`,
`local_inertia` and `fixed_rotation`. Register the rigid bodies before `finalize()`.

### `stepSimulation`, `performCollisionDetection`

Advance by a fixed interval with `w.step(dt)`. To refresh just the collision
data after a pose change, run these stages in order.

```python
w.compute_aabbs()
w.compute_overlapping_pairs()
w.compute_contacts()
print(w.num_pairs, w.num_contacts)
```

For custom pipelines, inspect `compute_overlapping_pairs_device`,
`compute_contacts_device`, `solve_joints` and `solve_and_integrate`. Some solver
paths already integrate positions. Calling `step` again advances time again.
On CUDA, `w.set_use_cuda_graph(True)` concerns the solve and integration tail.
A graph that includes the task and learner needs separate capture.

### Base poses, velocities and transforms

`get_body_states()` returns a host NumPy copy with one row per body. On CUDA this
downloads data. Use the row layout below for `getBasePositionAndOrientation`,
`getBaseVelocity`, `resetBasePositionAndOrientation` and `resetBaseVelocity`.

| Slice | Value in world coordinates |
|---|---|
| `0:3` | Position |
| `3:7` | Quaternion in x, y, z, w order |
| `7:10` | Linear velocity |
| `10:13` | Angular velocity |

`w.get_positions()` and `w.get_orientations()` return flat lists. Use
`w.set_body_states(rows, first=cube)` for a contiguous set of complete rows.
After teleporting bodies, clear stale contact caches. `w.clear_body_contacts(flags_ptr)`
takes a pointer to one `int32` flag per body. A nonzero flag marks that body for
a cold start. Keep the buffer valid on the world backend and order the update
on the world stream before the next step.

For Euler, matrix and quaternion conversion, use `mmp.Rotation` and `mmp.Slerp`.
The input angles here are radians.

```python
r = mmp.Rotation.from_euler("xyz", [0.1, 0.2, 0.3])
q_xyzw = r.as_quat()
matrix = r.as_matrix()
euler = r.as_euler("xyz")
direction = r.apply([1.0, 0.0, 0.0])
print(r.inv().apply(direction))
```

See [robots.py](../python/robots.py) for `quat_from_rpy`, `quat_mul`,
`quat_rotate` and `quat_to_matrix`. `w.body_point_to_local` converts a world
point to the selected body's local frame.

## 3. Controlling a robot

### Base, joints and links

PyBullet numbers the base as link −1. The native articulation tree starts
at body 0 and can merge fixed links. Lookup by name avoids relying on a
PyBullet joint index. Inspect `model.links`, `model.joints` and
`model.movable_joints` for `getNumJoints` and `getJointInfo`.

This standalone example uses the Piper assets. If they are outside the
installation, set `MMP_ROBOT_DATA` to the TDS `data` directory first.

```python
import metamorphysics as mmp
from metamorphysics import robots

robot_world = mmp.World(device="cpu", max_bodies=64, max_pairs_per_body=32)
robot_world.set_gravity([0, 0, -9.81])
ground = robot_world.register_plane_shape(0, 0, 1, 0)
robot_world.add_body(0, [0, 0, 0], shape=ground)
sim = robots.Coupling(robot_world, frame_dt=1 / 60, substeps=4)
arms = sim.add_robots(robots.piper(), num_copies=2, spacing=1.5)
robot_world.finalize()
sim.start()
print(arms.joint_names)
arms.set_targets([[0.25], [-0.25]], joints=[0])
sim.step(60)
print(arms.joint_positions()[:, 0])
arms.reset()
sim.sync()
```

The pair filter needs a static body when robots with multiple link bodies
use world IDs. Here the shared plane serves that role.
`add_robots` builds the collision proxies. `sim.start()` registers the robot
groups **after** `finalize()` and synchronizes the proxies. At the lower
level, `add_robot_model` takes topology, transforms, inertias and joint data.
`w.add_robot_group(model, link_bodies, colours, origins)` takes solver colours,
which schedule potentially interacting robots. Use world IDs separately
for collision isolation.

### Motors, joint state and forces

| PyBullet | Python port |
|---|---|
| `setJointMotorControl2`, `setJointMotorControlArray` | Use `arms.set_targets`, `set_gains`, `set_velocities` and `set_torques` for the selected joints across copies. The torque channel adds feedforward torque. Set position and velocity gains to zero for pure torque control. |
| `getJointState(s)`, `resetJointState` | Read `arms.q`, `arms.qd` and `arms.joint_positions()`. For a custom reset use the group's `set("q", q)` and `set("qd", qd)`, then `sim.sync()`. Review contact caches and targets too. |
| `getLinkState(s)` | `arms.link_bodies()` maps each copy's links to collision proxies, using −1 for missing proxies. Use `arms.articulation.link_poses(q)` for forward kinematics in the robot frame. Apply the copy's world origin when comparing poses. |
| `enableJointForceTorqueSensor` | A six-axis reaction wrench needs explicit reconstruction. `w.set_record_step_impulses(True)` records contact impulses at `w.step_impulses_ptr`. Joint acceleration and contact impulse are distinct quantities. |
| `applyExternalForce`, `applyExternalTorque` | For joint torques use `set_torques`. Use `set_robot_pick` for a compliant pull on a link. The robot array `push` contains split joint-stop velocities. It is unsuitable for applied forces. |

For rigid bodies, an impulse at the center of mass changes linear velocity by
impulse divided by mass. Off-center impulses also change angular momentum.
Preserve the frame and duration of an applied force when translating to impulses.

The low-level robot API uses `robot_world.get_robot_array(arms.index, name)`
and `set_robot_array(group, name, values)`. The `control` channel groups four
values per joint in the order target, kp, kd, feedforward torque. Velocity
targets use `target_velocity`. Inspect `robot_group_info` and
`articulation_stats` before writing buffers. `clear_robot_contacts` accepts a
group and a pointer to one `int32` reset flag per copy.

### Body IDs and removal

For `getNumBodies`, use `w.num_bodies`. IDs index dense arrays. Keep your own
name and asset metadata for `getBodyInfo`. For `removeBody`, rebuild a world
if topology changes. To park a body temporarily, disable both collision
filter fields and handle its motion explicitly. See [collision filters](#collision-filters).

### `createConstraint`, `changeConstraint`, `removeConstraint`

Choose one constructor below. Use local pivot coordinates, align both hinge
axes in world space at creation, and pass `breaking_threshold` as an optional
keyword. Create the constraints during scene setup.

| Type | Python call |
|---|---|
| Point to point | `w.create_point2point_constraint(a, b, pivot_a, pivot_b)` |
| Fixed | `w.create_fixed_constraint(a, b, pivot_a, pivot_b, rel_quat_xyzw)` |
| Hinge | `w.create_hinge_constraint(a, b, pivot_a, pivot_b, axis_a, axis_b)` |
| Slider | `w.create_slider_constraint(a, b, pivot_a, pivot_b, axis_a)` |
| Center-to-center distance | `w.create_distance_constraint(a, b, rest_length)` |

The slider uses A's local axis and preserves the initial relative orientation.
Keep each returned UID for `set_constraint_pivot_b`, `set_constraint_enabled`
or `remove_constraint`. Hinge and slider servos use `set_hinge_motors` and
`set_slider_motors`. The last limit is torque for hinges and force for sliders.
For `getNumConstraints` use `w.num_constraints`. To inspect the raw constraint
array at `w.constraints_ptr`, read `mmp.struct_layout["b4_GpuGenericConstraint"]`
for this build's size and offsets.

### Dynamics, simulation parameters and logging

| PyBullet | Metamorphysics |
|---|---|
| `getDynamicsInfo`, `changeDynamics` | Retain input parameters. Set mass, inertia and friction at body creation. Choose `w.set_inertia_model("exact")` or `"aabb"` before registration. Robot `mass_scale` scales both mass and rotational inertia. |
| `setTimeStep` | Pass seconds to `w.step(dt)`. A control frame can include several internal substeps. |
| `setPhysicsEngineParameter` | Before adding bodies choose `w.set_solver("pgs")`, `"primal_newton"` or `"dvi"`. Inspect `w.describe_solver()`. Configure with `set_pgs`, `set_primal_newton` or `set_dvi`. |
| `resetSimulation` | Reset arrays and caches for another episode with identical topology. Create a fresh world for a new scene. |
| `startStateLogging`, `stopStateLogging` | Save trajectories with NumPy or the scene helpers. See `profile_start`, `profile_stop`, `profile_report`, `readback_bytes` and `w.cuda_graph_stats()` for diagnostics. [render_boxes.py](../examples/python/render_boxes.py) supports video recording. |

For PGS, inspect `w.get_pgs()` and tune `substeps`, `push_iterations`,
`relax_iterations`, `contact_hertz` and `contact_damping_ratio` against observed
motion. The solver names and iteration counts alone cannot establish parity.

## 4. Deformables and cloth

For `loadSoftBody`, start with the [single tetrahedron](metamorphysics_quickstart_guide.md#deformables-and-cloth).
Build `w.engine.DeformableMesh(positions, tetrahedra, mass)` from rest positions
and zero-based tetrahedron indices. Register one particle body per node in
source order, then finalize. A `w.engine.DeformableBatch` record holds
`(first_body, mesh, mu, lambda_, damping, corotated)`. Choose `False` for
Neo-Hookean FEM or `True` for corotational FEM. Call `batch.step(dt)` before
`w.step(dt)`. Rebuild the batch after moving to another backend.

For a fixed pin, give the corresponding node body zero mass at registration.
A moving `createSoftBodyAnchor` requires a separate coupling to the rigid link.
For cloth, [the device bindings](../bindings/cloth_bindings.cpp) expose
`collect`, `compact`, `solve`, `append_contacts` and surface updates. These
take device buffers. The [sponge example](../examples/python/sponge/README.md)
also has a specialized reduced model for comparing deformation cost and grasp
quality. See the [Bullet 4 browser ports](https://github.com/bulletphysics/bullet4/blob/main/examples/README.md#deformable-demos)
of Bullet 3's DeformableDemo and ReducedDeformableDemo for full scenes.

## 5. Synthetic camera rendering

For `computeViewMatrix`, `computeProjectionMatrix` and `getCameraImage`,
first decide which output the task consumes.

- **A rendered frame.** Follow the [camera and viewer example](metamorphysics_quickstart_guide.md#visualizer-and-path-tracer)
  to set a target, distance, yaw, pitch and up axis, and to save an image.
  Bullet 4 provides OpenGL and TinyPathTracer. Python uses the browser binding
  or lower-level modules under `metamorphysics`.
- **Depth or a range sensor.** Build rays from the camera model. Cast them
  with `raycast_batch`. Range along a ray is its length times the hit fraction.
  Project onto the camera's optical axis for axial depth. Map body IDs to
  your labels if using collision geometry for segmentation.
- **Color, texture and geometry.** For `getVisualShapeData`,
  `changeVisualShape` and `loadTexture`, maintain a mapping between the
  collision bodies and visual instances. A visual mesh can differ from
  the collision proxy. Keep the mapping when changing materials.

For CUDA/OpenGL interop, see `sync_transforms_to_vbo`,
`sync_linked_transforms_to_vbo` and `sync_robot_visuals_to_vbo` in
[rendering examples](../examples/README.md). Check camera intrinsics, depth
units, clipping planes and the up axis against the source observations.

## 6. Collision detection queries

### `getOverlappingObjects`, `getAABB`, `getContactPoints`, `getClosestPoints`

After the collision stages in section 2, `w.aabbs_ptr` holds body bounds,
`w.pairs_ptr` holds broadphase candidates and `w.contacts_ptr` holds contact
manifolds. A candidate can have no contacts. A manifold can contain multiple
points. Use `w.num_pairs`, `w.num_contacts` and this build's `mmp.struct_layout`.
The pair list describes the registered scene. For arbitrary shape casts and
overlap queries, see [the native query API](https://github.com/bulletphysics/bullet4/tree/main/src/bullet4/query).

For pairs of **convex hull bodies**, use `w.convex_distances(pairs)` with an
`(N, 2)` array of body IDs. Inspect `status` as well as `distance`,
`point_a`, `point_b` and `normal`. Methods include `"bullet"`, `"jolt"` and
`"mujoco"`. Use `method="bullet", epa=True` for penetration estimates on
overlap. Device buffers use `compute_convex_distances`. External contact
generators can supply manifolds with `w.set_external_contacts`.

### `rayTest`, `rayTestBatch`

Use **endpoints** for ray tests. Run this against the settled cube in section 2.

```python
hit = w.raycast([0, 0, 2], [0, 0, -1])
assert hit is not None and hit["body"] == cube
starts = np.array([[0, 0, 2], [1, 0, 2]], dtype=np.float32)
ends = starts.copy()
ends[:, 2] = -1
ids, fraction, points, normals = w.raycast_batch(starts, ends)
print(ids, points[:, 2])
```

Expect the first ray to hit the cube and the second to hit the plane.
A single miss returns `None`. A batch miss gives body −1 and fraction 1.
For `w.raycast_batch_device`, use the `b4_RayInfo` and `b4_RayHit` layouts.
Initialize the ray's body exclusion field to −1 when no body should be skipped.

### Collision filters

Keep your shape handles for `getCollisionShapeData`. For more detail see
`w.concave_mesh_data`, `w.dat_shapes`, `mmp.convex_hull_faces` and
`robots.link_shapes`.

- **Groups and masks.** `w.set_body_collision_filters(contype, conaffinity)`
  takes one `int32` value per body in each array. A pair passes the bitmask
  test if either `contype[a] & conaffinity[b]` or `contype[b] & conaffinity[a]`
  is nonzero. Set **both** values to zero for a body that should collide
  with nothing. Check the pair matrix when porting `setCollisionFilterGroupMask`
  and `setCollisionFilterPair`.
- **Parallel environments.** Use `w.set_body_world(body, world_id)` or
  `w.set_body_worlds(world_ids)`. Distinct nonnegative IDs are isolated.
  ID −1 can collide with every world, useful for a shared floor.
- **Robot links.** Check `w.set_self_collision`, `set_self_collision_exclusion`
  and `set_self_collision_friction`. Confirm the contact pairs on a fixed pose.

## 7. Inverse dynamics and kinematics

- **`calculateInverseDynamics`** computes required torque. Bullet 4's
  `w.compute_robot_dynamics(h, gravity)` performs the forward calculation
  and updates `qdd`, motion axes, links and responses without integrating.
  Preserve your inverse-dynamics implementation until you validate a
  replacement against the original force, acceleration and frame conventions.
- **`calculateJacobian`, `calculateMassMatrix`** — For TDS models, inspect
  `metamorphysics.pytinydiffsim.point_jacobian` and `mass_matrix` in a
  TDS-enabled build. Bullet 4's `robot_response` computes a link's response
  to a unit impulse after `compute_robot_dynamics`.
- **`calculateInverseKinematics`** — Use `w.solve_robot_ik` for one or more
  link targets. Supply link indices of shape `(T,)`, world positions of
  shape `(copies, T, 3)` and optional XYZW orientations of shape
  `(copies, T, 4)`. See `help(mmp.NativeWorld.solve_robot_ik)` for seeds,
  limits, null-space reference posture and tolerances.

Continue from the two arms in section 3. Move the desired position of
`link6` up 1 cm on both copies. With `wait=True` (the default), unpack
both outputs.

```python
import numpy as np

ee_links = np.array([arms.articulation.link_names.index("link6")], dtype=np.int32)
target_positions = np.array([
    arms.articulation.link_poses(q)[ee_links, :3] for q in arms.q
])
target_positions += arms.origins[:, None, :]
target_positions[:, :, 2] += 0.01
q_solution, diagnostics = robot_world.solve_robot_ik(
    arms.index, links=ee_links, positions=target_positions,
    method="dls", max_iterations=20, damping=0.02, clamp=True,
)
print("Status and residual", diagnostics[:, 1:3])
assert np.all(diagnostics[:, 2] < 0.001)
```

The four diagnostic columns give iteration count, status, residual and row
count. Status 0 means failure, 1 means convergence and 2 means the target
was reached. Check status and residual before applying targets.
`write_targets=True` sends solutions directly to the robot PD targets.
An asynchronous call with `wait=False` returns `None`.

## 8. Reinforcement learning

Preserve the Gym environment's reset order, observation history, timing,
action scaling, rewards, terminations and timeouts. Run the original policy
in both simulators. Then batch environments, move work to the device and
measure again. An agent can use the [mmp-fast-rl skill](../skills/mmp-fast-rl/SKILL.md)
and [Rosetta Stones](../recipes/README.md) to trace the first disagreement and
evaluate the ported policy back in the source simulator.

You can keep a Python learner such as Stable Baselines behind your own
environment adapter. For CUDA training and inference from Python, see
[metamorphysics.ppo](../mmp_ppo/README.md) and the
[training exercise](metamorphysics_quickstart_guide.md#train-and-run-a-policy). Bullet 4 owns
[the native PPO library](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo)
for CPU and CUDA and [the native trainers and evaluators](https://github.com/bulletphysics/bullet4/tree/main/examples/cpp_rl).
See [browser recipes](metamorphysics_quickstart_guide.md#run-in-a-web-browser) for WebAssembly and WebGPU examples.

## 9. Virtual reality

An external application supplies headset and controller poses in place of
`getVREvents` and `setVRCameraState`. Map the poses into the simulation
frame and use `solve_robot_ik` or `set_robot_pick` for a simulated hand.

## 10. Debug GUI, lines, text and parameters

For debug lines, parameters, camera and input events, see the Python-defined
[Wave Grid example](../examples/python/example_browser_demo.py). Use
`define_params` for sliders and buttons, `ctx.scene.draw_line` for debug
geometry, `ctx.scene.set_camera` for the view and `ctx.status_text` for
diagnostics. Store application metadata in Python alongside the world.

For mouse picking, pass an origin and a **direction** to
`w.start_pick(ray_origin, ray_dir, max_dist=2000.0, anchor_body=-1)`.
If it returns a hit distance, pass that distance to
`w.drag_pick(ray_origin, ray_dir, hit_dist)`. Inspect `w.get_pick_segment()`
for drawing and release with `w.stop_pick()`.

## 11. Plugins

For `loadPlugin` and `executePluginCommand`, separate UI extensions from physics.

- Browser extensions register with `browser.add_plugin`. See the
  [file plugin](../examples/python/b4_io/studio_io_plugin.py).
- Custom kernels can use `w.bodies_ptr`, `w.inertias_ptr`, `w.contacts_ptr`,
  `w.robot_array_ptr` and `w.stream_ptr`. Check the layout on the running
  build, keep owners alive and synchronize streams. A native body record
  differs from the 13-column NumPy state. See `set_articulation_callback`,
  `set_articulation_native_callback` and `set_external_contacts` for
  integration hooks.

## 12. Build and install

Follow [the CPU or CUDA source install](metamorphysics_quickstart_guide.md#build-and-install).
Use separate build directories for each backend. In the active environment,
verify the module path, available backends and native layouts.

```bash
python -m metamorphysics.cli --describe --json
python -c "import metamorphysics as m; print(m.__file__); help(m.NativeWorld.add_body)"
python -I tests/smoke.py
```

The Example Browser uses `MMP_BUILD_BROWSER`. The TDS Python modules and
lower-level OpenGL binding use `MMP_BUILD_TDS`. The Python CUDA learner uses
`MMP_BUILD_PPO`. Rebuild the extension after changing the linked engine.

## 13. Support, tips and citation

For a reproducible issue, include the smallest scene that fails, the
`--describe` output, solver settings, first differing step, expected and
observed values, and `w.dropped_counts()`. See the
[example catalog](../examples/README.md), [agent index](../llms.txt) and
[project instructions](../AGENTS.md).

If you use this work, cite [Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](https://arxiv.org/abs/2612.29337).

```bibtex
@article{coumans2026metamorphysics,
  title   = {Metamorphysics: A {GPU} Physics Engine for {Real2Sim2Real} Robotics},
  author  = {Coumans, Erwin and Heiden, Eric and Birchfield, Stan},
  journal = {arXiv preprint arXiv:2612.29337},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.29337}
}
```
