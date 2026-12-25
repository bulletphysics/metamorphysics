"""k humanoids in one Metamorphysics world, all colliding with each other: the one-world scaling benchmark.

    python humanoids_one_world.py                        # 64 humanoids in a pytinyopengl3 window
    python humanoids_one_world.py 1024 --headless        # time 200 steps of 5 ms, no window
    python humanoids_one_world.py 16 --spacing 0.55      # close together: they fall into a pile
    python humanoids_one_world.py 131072 --headless --gpus 0,1   # split across two GPUs (World(device=[0, 1]))

The scene is that of the steel_one_world benchmark (Newton's Steel and MuJoCo Warp, in ineffable-mavrix): dm_control's
humanoid (assets/humanoid/humanoid.urdf: 21 hinges, 16 bodies of capsules and spheres), k of them on a square grid
--spacing apart, every one after the first turned 180 degrees about z. The first moves off at +x, the others at -x,
each at a speed uniform in [0.6, 1.8] m/s, and every motor holds a constant control uniform in [-1, 1], drawn in
that order from one seeded generator. There is no policy: they fall within about a second. Every link collides
with the ground, the other humanoids and its own humanoid's other branches.

Metamorphysics simulates all of it. Each humanoid is a robot with built-in dynamics (robots.py: the articulated
body algorithm on the GPU, a warp per robot) whose links' contacts are solved in the PGS solver's manifold model,
4 sub-steps per 5 ms step; the robots are coloured by each step's contacts (--colouring dynamic), so that humanoids
that touch no other humanoid are solved at once, or scheduled by the rigid contacts' cells (--colouring cells). The
joints' springs and damping are an implicit PD to the rest angle (0), the motors torques of gear * control, and the
joint ranges implicit stops.

--headless times --steps steps after 2 untimed ones (which size the buffers and record the step's CUDA graph),
prints ms per step and the torso heights, and with --csv appends a row. Without it, the humanoids are drawn in a
bundled pytinyopengl3 window, their poses written into the window's vertex buffer on the GPU; every --restart seconds they start
over. Right-drag picks a link, left-drag looks around from the eye, middle-drag pans, the wheel zooms, WASD/QE fly. Needs only metamorphysics and numpy (and pytinyopengl3
for the window). --seconds S quits the window after S simulated seconds and --capture DIR N writes every Nth drawn
frame to DIR (the dashboard's preview: dashboard/scenarios.json).
"""

import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

_COMMON = str(Path(__file__).resolve().parent / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import numpy as np

import metamorphysics as mmp
import profiling
from metamorphysics import robots
import viewer_sync

HERE = os.path.dirname(os.path.abspath(__file__))
from example_viewer import asset
URDF = str(asset("humanoid/humanoid.urdf"))
STEP = 0.005        # s, MuJoCo's timestep of the model
SUBSTEPS = 4
ARMATURE = 0.01     # of every hinge, as the model's
BASE_HEIGHT = 1.5   # m, the torso's at the start
FRICTION = 1.0
WARMUP = 2
# the motors in MuJoCo's order of actuators, the order of the controls' draws
MOTORS = ("abdomen_y", "abdomen_z", "abdomen_x", "right_hip_x", "right_hip_z", "right_hip_y", "right_knee",
          "right_ankle_x", "right_ankle_y", "left_hip_x", "left_hip_z", "left_hip_y", "left_knee", "left_ankle_x",
          "left_ankle_y", "right_shoulder1", "right_shoulder2", "right_elbow", "left_shoulder1", "left_shoulder2",
          "left_elbow")


def hinge_parameters(path):
  """{hinge: (gear, damping, spring stiffness)} from the URDF: limit effort and dynamics."""
  hinges = {}
  for joint in ET.parse(path).getroot().findall("joint"):
    if joint.get("type") == "revolute":
      dynamics = joint.find("dynamics")
      hinges[joint.get("name")] = (float(joint.find("limit").get("effort")), float(dynamics.get("damping")),
                                   float(dynamics.get("spring_stiffness")))
  return hinges


def initial_conditions(k):
  """Each humanoid's speed along x (the first +x, the others -x) and controls (k, motors), from one seeded
  generator in this order."""
  rng = np.random.default_rng(0)
  speeds = np.array([rng.uniform(0.6, 1.8) * (1 if n == 0 else -1) for n in range(k)])
  return speeds, rng.uniform(-1, 1, k * len(MOTORS)).astype(np.float32).reshape(k, len(MOTORS))


def grid(k, spacing):
  """Where each humanoid stands: rows of ceil(sqrt(k)) along x, spacing apart in x and y."""
  columns = int(math.ceil(math.sqrt(k)))
  origins = np.zeros((k, 3))
  origins[:, 0] = spacing * (np.arange(k) % columns)
  origins[:, 1] = spacing * (np.arange(k) // columns)
  return origins


class Humanoids:
  """k humanoids in one world, on a CUDA device (-1: the current one) or split across several (a list: World(device=
  [0, 1]), the module's world_split.py; halo: its depth in m, default the split's own)."""

  def __init__(self, k, spacing, device=-1, colouring="dynamic", broadphase="lbvh", halo=None,
               self_collision_exclusion="ancestors", substeps=SUBSTEPS, joint_limits=True,
               self_collision_friction=1.0):
    robots.NATIVE_CAPSULES = True  # (the URDF's capsules as Metamorphysics' capsules, not hulls)
    model = robots.load_urdf(URDF)
    self.humanoid = robots.Articulation(model, base_position=(0., 0., BASE_HEIGHT), armature=ARMATURE,
                                        joint_ranges="urdf" if joint_limits else None)
    links = sum(1 for link in model.links if link.collision_shapes)
    n = self.k = k
    self.origins = grid(k, spacing)
    # Room for the bodies (the ground and every link) and, rather than the defaults that suit bodies of
    # different shapes and meshes, for this scene's few shapes, few mesh pairs and compound pairs per body: 4
    # when the humanoids stand apart, 32 when they fall into a pile.
    bodies = 1 + links * n
    compound_pairs = (4 if spacing >= 2.0 else 32) * bodies
    world = self.world = mmp.World(max_bodies=bodies + 1000, max_pairs_per_body=32, max_mesh_vertices=100000,
                                   max_mesh_triangles=200000, broadphase=broadphase, device=device,
                                   **({"halo": halo} if isinstance(device, (list, tuple)) else {}),
                                   max_compound_pairs=compound_pairs, max_shapes=4096, max_tri_convex_pairs=4096)
    world.set_gravity([0, 0, -9.81])
    world.set_inertia_model("shape")
    # the solver's grid of cells over the scene, cells of at least 6 m
    extent = max(6.0, float((self.origins.max(axis=0) - self.origins.min(axis=0)).max()) + spacing)
    cells = int(min(64, max(8, 2 ** math.ceil(math.log2(max(1., extent / 6.))))))
    world.set_solver_grid_dimensions([cells, cells, 2])
    world.set_batch_cell_size(max(6., extent / cells))
    world.add_body(0., [0, 0, 0], [0, 0, 0, 1], world.register_plane_shape(0, 0, 1, 0), friction=FRICTION)
    # which humanoids' contacts are solved at the same time: "dynamic", colours from each step's contacts, or
    # "cells", the rigid contacts' cells and batches ("fixed": one colour per humanoid, one after the other)
    world.set_robot_colouring(colouring)
    self.coupling = robots.Coupling(world, frame_dt=STEP, substeps=substeps, self_collision=True)
    # which of a humanoid's own link pairs never touch: "ancestors" or MuJoCo's "parent" (World.set_self_collision_exclusion)
    world.set_self_collision_exclusion(self_collision_exclusion)
    # their friction with each other, as a factor of the links' (0: frictionless, as MuJoCo's model, condim 1)
    world.set_self_collision_friction(self_collision_friction)
    # all in world 0 of the pair filter: every link can touch every other humanoid's
    self.group = self.coupling.add_robots(self.humanoid, num_copies=n, origins=self.origins,
                                          worlds=np.zeros(n, dtype=np.int64), friction=FRICTION, visual_hulls=False)
    world.finalize()
    self.coupling.start()
    hinges = hinge_parameters(URDF)
    speeds, ctrl = initial_conditions(k)
    names = self.group.joint_names
    column = [MOTORS.index(name) for name in names]
    # per joint: PD target (the spring's rest angle), kp (its stiffness), kd (its damping), torque
    self.control = np.zeros((n, len(names), 4), dtype=np.float32)
    self.control[:, :, 1] = [hinges[name][2] for name in names]
    self.control[:, :, 2] = [hinges[name][1] for name in names]
    self.control[:, :, 3] = ctrl[:, column] * np.array([hinges[name][0] for name in names], dtype=np.float32)
    self.q = np.tile(self.humanoid.default_q, (n, 1))
    self.q[1:, 3:7] = [0., 0., 1., 0.]  # all but the first: 180 degrees about z (x, y, z, w)
    self.qd = np.zeros((n, self.humanoid.num_dofs))
    self.qd[:, 3] = speeds  # the base's velocity (after its angular velocity), in the world's axes
    self.reset()

  def reset(self):
    """The humanoids at their start."""
    self.group.set("q", self.q)
    self.group.set("qd", self.qd)
    self.group.set("control", self.control)
    self.coupling.sync()

  def step(self):
    self.coupling.step()

  def check(self):
    """The torso heights (raises on NaN) and the counts of anything dropped for lack of room."""
    q = self.group.q
    if np.isnan(q).any():
      raise RuntimeError("NaN in the humanoids' state")
    return q[:, 2], {key: value for key, value in self.world.dropped_counts().items() if value}


def series(args):
  """The run's name in the CSV (a line of one_world/plot.py): --series, or mmp_builtin, with _cells or _fixed for
  those colourings, _lbvh for that broadphase (mmp_builtin alone is sap) and _2gpu (or _<n>gpu) when split across GPUs."""
  if args.series:
    return args.series
  name = "mmp_builtin" + ("" if args.colouring == "dynamic" else "_" + args.colouring)
  if args.broadphase != "sap":
    name += "_" + args.broadphase
  if args.gpus:
    name += "_%dgpu" % len(set(args.gpus.split(",")))
  return name


COLUMNS = ["solver", "spacing_m", "humanoids", "steps", "ms_per_step", "gpu_gib", "stopped_by", "gpu"]


def gpus_used(devices):
  """The GPUs of a run, as the CSV's gpu column: how many and their model, such as 2x NVIDIA GeForce RTX 5090."""
  devices = sorted(set(devices))
  names = sorted({mmp.device_name(d) for d in devices})
  return "%dx %s" % (len(devices), " + ".join(names))


def write_row(args, humanoids, ms, gib, dropped, gpu):
  """A row of one_world/plot.py's CSV (the columns of one_world/sweep.sh's and steel_one_world's, and the GPUs);
  appended to an existing CSV in its own columns."""
  row = {"solver": series(args), "spacing_m": args.spacing, "humanoids": humanoids, "steps": args.steps,
         "ms_per_step": "%.3f" % ms, "gpu_gib": "%.1f" % gib, "stopped_by": "dropped contacts" if dropped else "",
         "gpu": gpu}
  columns = COLUMNS
  if os.path.exists(args.csv) and os.path.getsize(args.csv):
    with open(args.csv, newline="") as f:
      columns = next(csv.reader(f))
  with open(args.csv, "a", newline="") as f:
    writer = csv.DictWriter(f, columns, extrasaction="ignore")
    if columns is COLUMNS:
      writer.writeheader()
    writer.writerow(row)


def headless(args, scene):
  """Times --steps steps; on one GPU or split across several (--gpus: World(device=[0, 1]))."""
  world = scene.world
  for _ in range(WARMUP):
    scene.step()
  world.synchronize()
  graphs = world.cuda_graph_stats()
  profiler = profiling.Profiler(args.profile, "humanoids_one_world.py: %d humanoids" % scene.k)
  profiler.frame()  # (starts collecting)
  start = time.perf_counter()
  mover = viewer_sync.Mover(world, args)
  for step in range(args.steps):
    mover.update()
    scene.step()
    if step + 1 < args.steps:
      profiler.frame()
  world.synchronize()
  ms = (time.perf_counter() - start) / args.steps * 1e3
  profiler.frame()  # (the last step's, once the GPU is through, so the wall time covers it)
  graphs = {key: value - graphs.get(key, 0) for key, value in world.cuda_graph_stats().items()}
  heights, dropped = scene.check()
  devices = world.devices
  gib = []
  for device in devices:
    memory = mmp.device_memory(device)
    gib.append((memory["total"] - memory["free"]) / 2**30)
  if len(devices) > 1:
    kinds = sorted({p["kind"] for p in world.peers})
    print("%d humanoids %g m apart on GPUs %s (%s; %s): %.3f ms per step of %g ms, %s GiB in use" % (
        scene.k, args.spacing, ",".join(map(str, devices)), world.describe(), ", ".join(kinds), ms, STEP * 1e3,
        " + ".join("%.1f" % g for g in gib)))
  else:
    print("%d humanoids %g m apart: %.3f ms per step of %g ms, %.1f GiB in use on %s" % (
        scene.k, args.spacing, ms, STEP * 1e3, gib[0], mmp.device_name(world.device)))
  print("torso height after %.2f s: mean %.2f m, min %.2f m; robot colours %s%s" % (
      (WARMUP + args.steps) * STEP, heights.mean(), heights.min(), world.robot_colour_stats(),
      "; DROPPED %s" % dropped if dropped else ""))
  # (each step is captured into one CUDA graph and launched as one: captures should be one per step, and
  # instantiations few, see World.cuda_graph_stats)
  print("in the timed steps: CUDA graphs %s" % graphs)
  profiler.report()
  if args.csv:
    write_row(args, scene.k, ms, max(gib), dropped, gpus_used(devices))


def import_pytinyopengl3():
  from example_viewer import tiny_viewer
  pytinyopengl3 = tiny_viewer()
  return pytinyopengl3


def capsule_mesh(radius, half_height, sides=16, rings=4):
  """A low-poly capsule along z for the renderer (x y z w, normal, u v per vertex), smooth shaded and wound
  counter-clockwise from outside: `sides` around and `rings` per hemisphere, 2 + 2 * rings * sides vertices
  (130). pytinyopengl3's own capsule is its sphere mesh of 5376 vertices, which at thousands of humanoids
  makes the drawing vertex bound."""
  latitudes = [-0.5 * math.pi + math.pi / 2 * k / rings for k in range(1, rings + 1)]  # bottom, up to the equator
  rows = [(t, -half_height) for t in latitudes] + [(-t, half_height) for t in reversed(latitudes)]
  vertices = []
  def vertex(t, a, z):
    n = (math.cos(t) * math.cos(a), math.cos(t) * math.sin(a), math.sin(t))
    vertices.extend([radius * n[0], radius * n[1], radius * n[2] + z, 1., n[0], n[1], n[2], a / (2 * math.pi),
                     0.5 + 0.5 * n[2]])
  vertex(-0.5 * math.pi, 0., -half_height)  # 0: the bottom pole
  for t, z in rows:
    for j in range(sides):
      vertex(t, 2 * math.pi * j / sides, z)
  vertex(0.5 * math.pi, 0., half_height)  # the top pole
  top = 1 + len(rows) * sides
  ring = lambda r, j: 1 + r * sides + j % sides
  indices = []
  for j in range(sides):
    indices += [0, ring(0, j + 1), ring(0, j)]
    indices += [top, ring(len(rows) - 1, j), ring(len(rows) - 1, j + 1)]
    for r in range(len(rows) - 1):
      indices += [ring(r, j), ring(r, j + 1), ring(r + 1, j), ring(r, j + 1), ring(r + 1, j + 1), ring(r + 1, j)]
  return vertices, indices


class ShadowFit:
  """Sizes the shadow map to the view: the renderer centres it on the camera's target, and its half-size here is
  1.5 times the camera's distance (at least 10 m, at most the grid), so the shadows near the target stay crisp at
  any zoom. Changing the size re-creates the shadow map, so it changes only once the fit is off by over 25%."""

  def __init__(self, renderer, largest, picker):
    self.renderer, self.largest, self.size, self.picker = renderer, largest, None, picker

  def update(self):
    if not hasattr(self.renderer, "set_shadow_map_world_size"):
      return
    distance = self.picker._distance
    size = min(self.largest, max(10.0, 1.5 * distance))
    if self.size is None or not 0.8 < size / self.size < 1.25:
      self.renderer.set_shadow_map_world_size(size)
      self.size = size


def gl_finish():
  """glFinish of the current OpenGL context (pytinyopengl3 has none): from libGL, else from PyOpenGL."""
  import ctypes
  import ctypes.util
  for name in ("libGL.so.1", ctypes.util.find_library("GL")):
    try:
      return getattr(ctypes.CDLL(name), "glFinish")
    except (OSError, TypeError, AttributeError):
      pass
  try:
    from OpenGL.GL import glFinish
    return glFinish
  except ImportError:
    raise SystemExit("--gl-finish: no glFinish (neither libGL nor PyOpenGL)")


# a colour per humanoid, in turn
PALETTE = [(0.16, 0.47, 0.84), (0.92, 0.41, 0.20), (0.11, 0.69, 0.48), (0.93, 0.63, 0.0), (0.91, 0.48, 0.64),
           (0.0, 0.51, 0.0), (0.38, 0.31, 0.84), (0.89, 0.29, 0.28)]


def window(args, scene):
  """The URDF's visual capsules and spheres at the links' poses, which World.sync_robot_visuals_to_vbo writes into
  the renderer's instance buffer on the GPU each frame."""
  g = import_pytinyopengl3()
  # one instance per visual capsule or sphere of every humanoid, plus the floor (the default capacity, 262144,
  # overflows at 16384 humanoids)
  per_humanoid = sum(v["type"] in ("capsule", "sphere") for link in scene.humanoid.model.links for v in link.visual_shapes)
  app = g.TinyOpenGL3App("Metamorphysics: %d humanoids in one world" % scene.k, args.width, args.height,
                         maxNumObjectCapacity=max(262144, scene.k * per_humanoid + 16))
  app.set_up_axis(2)
  app.set_background_color(0.6, 0.7, 0.85)
  renderer = app.renderer
  span = float(scene.origins.max()) + args.spacing
  renderer.shadows = True
  # all shapes first, then the instances (registering a shape drops the instances made before)
  floor = app.register_cube_shape(1., 1., 1., -1, 4.)
  white = renderer.register_texture([255] * (4 * 4 * 3), 4, 4, True)  # (the default texture is a checker)
  # low-poly shapes: thousands of humanoids are tens of thousands of instances, so vertices per shape are what
  # the drawing costs (instancing shares the mesh, not the per-instance vertex work)
  sphere = app.register_graphics_unit_sphere_shape(g.EnumSphereLevelOfDetail.SPHERE_LOD_LOW, white)
  visuals = []  # (link, position, orientation, shape, scaling) of one humanoid
  capsules = {}
  for l, link in enumerate(scene.humanoid.model.links):
    for v in link.visual_shapes:
      if v["type"] == "capsule":
        size = (v["radius"], 0.5 * v["length"])
        if size not in capsules:
          capsules[size] = renderer.register_shape(*capsule_mesh(float(size[0]), float(size[1])), white, False)
        shape, scaling = capsules[size], (1., 1., 1.)
      elif v["type"] == "sphere":
        shape, scaling = sphere, (v["radius"],) * 3
      else:
        continue
      visuals.append((l, v["xyz"], robots.quat_from_rpy(v["rpy"]), shape, scaling))
  half = 0.5 * span + 20.
  # a floor 1 m thick, its top at z = 0: the shadow map holds back faces (front faces culled), and the bottom of a
  # thin floor is within a texel's depth of its top, which then shadows itself in stripes (acne)
  renderer.register_graphics_instance(floor, g.TinyVector3f(0.5 * span, 0.5 * span, -0.5),
                                      g.TinyQuaternionf(0., 0., 0., 1.), g.TinyVector3f(0.55, 0.55, 0.55),
                                      g.TinyVector3f(half, half, 0.5), 1., True)
  # (one call per shape: each call costs more the more instances there are)
  copies, links, positions, orientations, ids = [], [], [], [], []
  for shape in {v[3] for v in visuals}:
    mine = [v for v in visuals if v[3] == shape]
    rows = [(copy, v) for copy in range(scene.k) for v in mine]
    ids += renderer.register_graphics_instances(
        shape, [g.TinyVector3f(0., 0., -10.)] * len(rows), [g.TinyQuaternionf(0., 0., 0., 1.)] * len(rows),
        [g.TinyVector3f(*PALETTE[copy % len(PALETTE)]) for copy, _ in rows],
        [g.TinyVector3f(*[float(s) for s in v[4]]) for _, v in rows], 1., True)
    for copy, (l, position, orientation, _, _) in rows:
      copies.append(copy)
      links.append(l)
      positions.append(position)
      orientations.append(orientation)
  renderer.write_transforms()
  slots = np.asarray(renderer.get_internal_instance_indices(np.array(ids, dtype=np.int32)), dtype=np.int32)
  world = scene.world
  world.set_robot_visuals(np.full(len(copies), scene.group.index, dtype=np.int32), np.array(copies, dtype=np.int32),
                          np.array(links, dtype=np.int32), np.array(positions, dtype=np.float32),
                          np.array(orientations, dtype=np.float32), slots)
  camera = g.TinyCamera()
  camera.set_camera_up_axis(2)
  # close to the origin's corner of the grid, looking into it: the nearest humanoids fill the view and the rest
  # recede behind them (the grid can be hundreds of metres across; zoom out with the wheel)
  near = min(0.5 * (span - args.spacing), 2.0 * args.spacing)
  camera.set_camera_distance(max(4.0, min(0.9 * span + 3.0, 10.0)))
  camera.set_camera_pitch(-25.)
  camera.set_camera_yaw(-45.)  # (from outside the corner, along the grid's diagonal)
  camera.set_camera_target_position(near, near, 0.4)
  renderer.set_camera(camera)
  # the mouse and keyboard as in tds_robots' scenes: right-drag picks a link, left-drag looks around from the eye,
  # middle-drag pans, the wheel zooms, WASD/QE fly (before the picker's first frame, so it sees the keys)
  import picking
  from viewer_controls import FlyCamera
  picker = picking.RobotPicker(app, world, g, camera, scene.coupling)
  picker.set_camera_state(-45., -25., float(max(4.0, min(0.9 * span + 3.0, 10.0))))
  picker.look_from_eye = True
  fly = FlyCamera(app=app, g=g, camera=camera, picker=picker)
  print("right-drag picks a link; left-drag looks around, middle-drag pans, the wheel zooms, WASD/QE fly "
        "(Shift faster), Esc quits", flush=True)
  shadows = ShadowFit(renderer, max(10.0, span + 4.0), picker)
  mover = viewer_sync.Mover(world, args, app=app, title="Metamorphysics: %d humanoids in one world" % scene.k)

  frame_dt = args.every * STEP
  steps = 0
  # (per drawn frame of --every steps; the zone around the drawing shows the time the GPU waited for it)
  profiler = profiling.Profiler(args.profile, "humanoids_one_world.py: %d humanoids, %d steps a frame" % (
      scene.k, args.every), unit="frame")
  # OpenGL and CUDA take turns on the GPU, and a CUDA zone's events count the drawing done in between.
  # --isolate-draw: the steps are done before the drawing starts, and the drawing (glFinish) before the next
  # steps start, so the GPU runs the two one after the other: the steps' zones are their own and draw is the
  # drawing's time. --gl-finish: only the second.
  finish = gl_finish() if args.isolate_draw or args.gl_finish else None
  if args.capture:
    os.makedirs(args.capture[0], exist_ok=True)
  frames = 0  # (drawn, over the restarts)
  start = time.perf_counter()
  while not app.window.requested_exit() and not fly.escape:
    mover.update()
    picker.update()
    fly.fly()
    for _ in range(args.every):
      scene.step()
    steps += args.every
    frames += 1
    if args.isolate_draw:
      world.synchronize()  # (the steps are done before the drawing starts)
    with profiler.zone("draw"):
      viewer_sync.draw(app, world, num_bodies=0, robot_visuals=0)   # (the interop, or host arrays on the CPU)
      renderer.update_camera(2)
      shadows.update()
      if args.capture and frames % int(args.capture[1]) == 0:
        app.dump_next_frame_to_png(os.path.join(args.capture[0], "frame_%05d.png" % frames))
      renderer.render_scene()
      app.swap_buffer()
      if finish:
        finish()  # (and the drawing is done before the next steps start)
    profiler.frame()
    if args.seconds and frames * frame_dt >= args.seconds - 1e-9:
      break
    if steps * STEP >= args.restart:
      heights, dropped = scene.check()
      print("after %.2f s: torso height mean %.2f m, min %.2f m%s" % (
          steps * STEP, heights.mean(), heights.min(), "; DROPPED %s" % dropped if dropped else ""), flush=True)
      scene.reset()
      steps = 0
      start = time.perf_counter()
    delay = start + steps / args.every * frame_dt - time.perf_counter()  # (real time, unless it is slower)
    if delay > 0:
      time.sleep(delay)
  profiler.report()
  # (pytinyopengl3's static destructors crash at the interpreter's exit, see picking.exit_now)
  sys.stdout.flush()
  os._exit(0)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("humanoids", type=int, nargs="?", default=64)
  parser.add_argument("--spacing", type=float, default=3.0, help="m between neighbours on the grid (default 3)")
  parser.add_argument("--headless", action="store_true", help="time the steps without a window")
  parser.add_argument("--steps", type=int, default=200, help="--headless: steps to time (default 200)")
  parser.add_argument("--csv", default=None,
                      help="--headless: append a row to this CSV file (one_world/plot.py draws it)")
  parser.add_argument("--series", default=None,
                      help="--csv: the run's name, a line of its own in one_world/plot.py (default mmp_builtin, with "
                           "_cells, _fixed and _2gpu for those settings); for other settings, such as --spacing")
  parser.add_argument("--device", type=int, default=-1, help="CUDA device (default the current one)")
  parser.add_argument("--gpus", default=None,
                      help="--headless: split the world across these CUDA devices (such as 0,1), a slab along x each "
                           "(World(device=[0, 1]), the module's world_split.py)")
  parser.add_argument("--halo", type=float, default=None,
                      help="--gpus: m of the scene copied on each side of a cut (default: the split's, from the shapes)")
  parser.add_argument("--colouring", choices=("dynamic", "cells", "fixed"), default="dynamic",
                      help="how the humanoids' contacts are scheduled (World.set_robot_colouring; default dynamic)")
  parser.add_argument("--broadphase", choices=("lbvh", "sap", "robot_lbvh", "robot_sap"), default="lbvh",
                      help="lbvh: a linear BVH of the bodies' AABBs (default); sap: sweep and prune along one axis, "
                           "faster for a few thousand humanoids, slower for a large grid, whose rows all overlap "
                           "along the sweep's axis; robot_lbvh, robot_sap: either of them over one box per humanoid, "
                           "then its links (MMP_GpuRobotBroadphaseCUDA)")
  parser.add_argument("--every", type=int, default=4, help="steps per drawn frame (default 4: 50 frames a second)")
  parser.add_argument("--restart", type=float, default=3.0, help="seconds after which the humanoids start over")
  parser.add_argument("--seconds", type=float, default=0.0,
                      help="in the window: quit after this many simulated seconds (default: run until closed)")
  parser.add_argument("--capture", nargs=2, metavar=("DIR", "EVERY"),
                      help="in the window: write every EVERY-th drawn frame to DIR/frame_N.png (the dashboard's "
                           "animated preview)")
  parser.add_argument("--width", type=int, default=1600)
  parser.add_argument("--height", type=int, default=900)
  parser.add_argument("--profile", action="store_true",
                      help="print the zone hierarchy at the end, the zones timed on the GPU by CUDA events (event "
                           "nodes of the captured step): nothing waits on the CPU and the step keeps its CUDA graph")
  profiling.add_tables_argument(parser)
  parser.add_argument("--isolate-draw", action="store_true",
                      help="in the window: wait for the steps on the GPU before drawing and for OpenGL (glFinish) "
                           "after, so that with --profile the steps' zones exclude the drawing and draw is its own "
                           "time (the GPU no longer overlaps the two)")
  parser.add_argument("--gl-finish", action="store_true",
                      help="in the window: only the glFinish after drawing (part of --isolate-draw)")
  parser.add_argument("--pgs", action="append", default=[], metavar="KEY=VALUE",
                      help="another World.set_pgs option, such as warm_starting=False (repeatable)")
  parser.add_argument("--no-joint-limits", action="store_true", help="no joint limits (for comparisons)")
  parser.add_argument("--substeps", type=int, default=SUBSTEPS,
                      help="sub-steps of the 5 ms step (default %d)" % SUBSTEPS)
  parser.add_argument("--self-collision-exclusion", choices=("ancestors", "parent"), default="ancestors",
                      help="a humanoid's own link pairs that never touch: a link and all its ancestors (default), or "
                           "only its nearest ancestor with shapes, as MuJoCo (World.set_self_collision_exclusion)")
  parser.add_argument("--self-collision-friction", type=float, default=1.0,
                      help="the friction of a humanoid's contacts with itself, as a factor of the links' (default 1); "
                           "0: frictionless, as MuJoCo's model (condim 1) (World.set_self_collision_friction)")
  parser.add_argument("--speculative", type=float, default=None,
                      help="speculative contact distance [m] of capsules, spheres and hulls (default: the coupling's, "
                           "spheres' usual 5 cm; 0: none)")
  viewer_sync.add_arguments(parser)
  args = parser.parse_args()
  if (args.isolate_draw or args.gl_finish or args.capture or args.seconds) and args.headless:
    raise SystemExit("--isolate-draw, --gl-finish, --capture, --seconds: in the window (headless there is no "
                     "drawing; --steps sets the timed steps)")
  if args.profile:
    profiling.GPU = True  # (here --profile is always --profile-gpu: no synchronised zones)
  device = args.device
  if args.gpus:
    if not args.headless:
      raise SystemExit("--gpus: with --headless (the window draws one GPU's world)")
    if args.profile:
      raise SystemExit("--profile: not with --gpus (one GPU's world)")
    device = sorted({int(d) for d in args.gpus.split(",")})
    device = device if len(device) > 1 else device[0]
  scene = Humanoids(args.humanoids, args.spacing, device, args.colouring, broadphase=args.broadphase, halo=args.halo,
                    self_collision_exclusion=args.self_collision_exclusion, substeps=args.substeps,
                    self_collision_friction=args.self_collision_friction,
                    joint_limits=not args.no_joint_limits)
  if args.pgs:  # (any other option of World.set_pgs, as KEY=VALUE: a Python literal)
    import ast
    scene.world.set_pgs(**{key: ast.literal_eval(value) for key, value in (o.split("=", 1) for o in args.pgs)})
  if args.speculative is not None:  # (capsules and spheres reach the sphere distance; 0: none)
    scene.world.set_speculative_contacts(convex=args.speculative, sphere=args.speculative)
  if args.headless:
    headless(args, scene)
  else:
    window(args, scene)


if __name__ == "__main__":
  main()
