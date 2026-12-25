"""Robots of Tiny Differentiable Simulator's baked worlds (tds_bake) in
Metamorphysics worlds.

A world baked with the solver "external" (tds_bake.World(..., solver="external"))
has kernels for the robots' dynamics only. Coupling puts copies of its robots into
a Metamorphysics world (import metamorphysics), which finds all their contacts
- any link against any body, terrain, or other robot - with its broadphase and
narrowphase, and solves them in its PGS solver with each robot as one
articulated body (see metamorphysics' MMP_GpuArticulationsCUDA.h):

  import metamorphysics as mmp
  from metamorphysics import tds_bake  # standalone wheel with public TDS uses import tds_bake
  from metamorphysics.tds_bake import examples  # or from tds_bake import examples
  from metamorphysics import tds_coupling

  baked = tds_bake.bake(examples.g1_external())
  world = mmp.World(max_bodies=20000, max_pairs_per_body=64,
                    max_mesh_vertices=100000, max_mesh_triangles=200000)
  ground = world.register_plane_shape(0, 0, 1, 0)
  world.add_body(0., [0, 0, 0], [0, 0, 0, 1], ground, friction=1.)
  coupling = tds_coupling.Coupling(world)
  g1 = coupling.add_robots(baked, num_copies=64, spacing=4.)
  box = world.add_body(1., [0.5, 0, 0.2], [0, 0, 0, 1], box_shape, friction=0.8)
  coupling.set_body_world(box, 0)       # only with copy 0 of the robots
  world.finalize()
  coupling.start()
  for frame in range(600):
    g1.batch.set("control", ...)        # PD targets, kp, kd per copy
    coupling.step()                     # world.step(coupling.frame_dt)
  state = g1.batch.get("state")

The robots' arrays stay on the GPU: Metamorphysics reads and writes them on its
stream, through which their kernels then run too. Copy i of a group is in
world i of the pair filter (bodies of different worlds do not collide) and at
origins[i]; the robots' state is in the frame of their origin.

The robots' kernels run at Metamorphysics' events (BEGIN_STEP, PREDICT, ...): with
one group of robots and a tds_bake whose batches have programs
(Batch.program), from a native callback without Python, which the world records
into its CUDA graphs with the rest of the step (Coupling(native=True), the
default); otherwise from a Python callback (on_event), which turns the graphs off.

The links' collision shapes are their URDF collision shapes, boxes, spheres,
cylinders, capsules and meshes (convex hulls), with the contact spheres of the
world's "collision" settings, or the convex hulls of the visual meshes of the
links without any (visual_hulls). Links of one robot do not collide with each
other (with Coupling(self_collision=True) links of different branches do, a
link never with its ancestors).
"""

import numpy as np

# the shapes of links, shared with the robots with built-in dynamics
if __package__:
    from .robots import (ShapeCache, grid_origins, link_shapes, load_mesh, quat_from_rpy, quat_mul,
                         quat_rotate, shape_points, support_points)
else:  # Checkout scripts also use this file as a top-level module.
    from robots import (ShapeCache, grid_origins, link_shapes, load_mesh, quat_from_rpy, quat_mul,
                        quat_rotate, shape_points, support_points)

# MMP_GpuArticulationsCUDA's events, see Metamorphysics'
# World.set_articulation_callback
BEGIN_STEP, PREDICT, ADVANCE, END_SUBSTEP, END_STEP = range(5)

# --- robots in a Metamorphysics world -------------------------------------------


class RobotGroup:
  """num_copies copies of the robots of a baked world (solver "external") in a
  Metamorphysics world, simulated as one batch: batch (a tds_bake.Batch) has
  their state and control, and Metamorphysics solves their contacts. Created
  by Coupling.add_robots."""

  def __init__(self, coupling, baked, num_copies, origins, worlds, friction,
               link_mass, visual_hulls, mesh_pieces):
    if baked.solver != "external":
      raise ValueError("the world %r is baked with the solver %r; bake it with "
                       "solver=\"external\" for Metamorphysics" %
                       (baked.name, baked.solver))
    self.coupling = coupling
    self.baked = baked
    if baked.device != coupling.world.device:
      raise ValueError(
          "the Metamorphysics world is on CUDA device %d and the baked world on "
          "device %d: load it there, tds_bake.bake(..., device=%d)" %
          (coupling.world.device, baked.device, coupling.world.device))
    self.num_copies = int(num_copies)
    self.origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    if len(self.origins) != self.num_copies:
      raise ValueError("origins needs one position per copy")
    self.worlds = np.asarray(worlds, dtype=np.int64)
    self.batch = baked.batch(self.num_copies, backend="cuda", precision="float")
    world = coupling.world
    self.batch.stream = world.stream_ptr
    self.state_dim = baked.state_dim
    self.velocity_dim = baked.layout["velocity_dim"]
    # the bodies of the links: body_links[name][copy][link], -1 without shape
    self.body_links = {}
    self.instances = {}
    links = self.batch.links()  # (copies, links, 7), in the robots' frame
    for name, body in baked.bodies.items():
      info = baked.urdf_info(name)
      spec = next(b for b in baked.spec["bodies"] if b["name"] == name)
      collision = spec.get("collision", {})
      body_friction = spec.get("friction")
      if body_friction is None:
        body_friction = friction
      shapes = []
      for l, link in enumerate(body.links):
        key = (baked.urdf_files[name], link, repr(collision), visual_hulls,
               mesh_pieces)
        shapes.append(coupling.shapes.link_shape(
            key, link_shapes(info, link, collision, visual_hulls,
                             mesh_pieces)))
      per_copy = []
      for i in range(self.num_copies):
        bodies = []
        for l, shape in enumerate(shapes):
          if shape is None:
            bodies.append(-1)
            continue
          pose = links[i, body.link_offset + l]
          position = (pose[:3] + self.origins[i]).tolist()
          b = world.add_body(float(link_mass), position, pose[3:].tolist(),
                             shape, friction=float(body_friction))
          coupling._body_world(b, int(self.worlds[i]))
          bodies.append(b)
        per_copy.append(bodies)
      self.body_links[name] = per_copy
    self._started = False
    self._joint_limits = {}  # body name: {joint name: (lower, upper)}, set_joint_limits

  def set_joint_limits(self, limits, name=None):
    """Joint limits as rows of Metamorphysics' contact solve, for robots baked without their own
    (World.set_joint_limit_rows, set_articulation_type_limits): {joint name: (lower, upper)} of a robot
    (default: the first). Before start()."""
    if self._started:
      raise RuntimeError("set_joint_limits: before start()")
    if name is None:
      name = next(iter(self.baked.bodies))
    self._joint_limits[name] = dict(limits)

  @property
  def frame_dt(self):
    return self.baked.dt * self.baked.substeps

  def link_bodies(self, name=None):
    """The bodies of the links of a robot (default: the first), as an array
    (copies, links), -1 for links without collision shapes."""
    if name is None:
      name = next(iter(self.baked.bodies))
    return np.array(self.body_links[name], dtype=np.int64)

  def _start(self, colours):
    """colours(world): the next free colour of a robot in the world."""
    world = self.coupling.world
    b = self.batch._batch
    n = self.num_copies
    qd = b.device_pointer("velocity")
    state = b.device_pointer("state")
    factor = b.device_pointer("factor")
    axis = b.device_pointer("dof_axis")
    links = b.device_pointer("links")
    # float32 offsets of a body's arrays: element k of copy i at
    # pointer[k * n + i]
    size = 4
    for c, (name, body) in enumerate(self.baked.bodies.items()):
      t = world.add_articulation_type(body.parent, body.factor_index,
                                      body.link_dofs)
      limits = self._joint_limits.get(name)
      if limits:
        # each limited joint's degree of freedom, and its coordinate in the
        # robot's positions (the state's q)
        joints = [j for j, joint in enumerate(body.joint_names) if joint in limits]
        world.set_articulation_type_limits(
            t, [int(body.joint_qd[j] - body.qd.start) for j in joints],
            [int(body.joint_q[j] - body.q.start) for j in joints],
            [float(limits[body.joint_names[j]][0]) for j in joints],
            [float(limits[body.joint_names[j]][1]) for j in joints])
      self.instances[name] = []
      for i in range(n):
        index = world.add_articulation(
            t,
            qd + size * (body.velocity_offset * n + i),
            factor + size * (body.factor_offset * n + i),
            axis + size * (6 * body.velocity_offset * n + i),
            links + size * (7 * body.link_offset * n + i),
            n,
            self.body_links[name][i],
            colour=colours(int(self.worlds[i])),
            origin=[float(x) for x in self.origins[i]])
        if limits:
          world.set_articulation_positions(index, state + size * (body.q.start * n + i))
        self.instances[name].append(index)
    self._started = True

  def program_events(self):
    """The batch's operations at each event, for a native program."""
    return {
        BEGIN_STEP: [("launch", "articulation")],
        PREDICT: [("launch", "predict")],
        ADVANCE: [("launch", "advance"), ("copy", "state", "next_state")],
        END_SUBSTEP: [("copy_elements", "state", self.state_dim - self.velocity_dim, "velocity", 0,
                       self.velocity_dim)],
    }

  def on_event(self, event, substep):
    b = self.batch._batch
    if event == BEGIN_STEP:
      b.launch("articulation")
    elif event == PREDICT:
      b.launch("predict")
    elif event == ADVANCE:
      b.launch("advance")
      b.copy("state", "next_state")
    elif event == END_SUBSTEP:
      # the joint velocities after the relax pass
      b.copy_elements("state", self.state_dim - self.velocity_dim, "velocity",
                      0, self.velocity_dim)

  def reset(self, copies=None, state=None):
    """Sets the state of all copies (or of the given ones) to the initial
    state (or the given one) and moves their links there; call
    Coupling.sync() after resetting groups."""
    self.batch.reset(copies, state)
    self.batch._batch.launch("links")

  # --- as robots.RobotGroup, for the first robot of the baked world ---------------

  @property
  def _body(self):
    return next(iter(self.baked.bodies.values()))

  @property
  def joint_names(self):
    return list(self._body.actuator_names)

  def joint_index(self, name):
    return self.joint_names.index(name)

  def _joints(self, joints):
    if joints is None:
      return np.arange(self._body.num_actuators)
    return np.array([self.joint_index(j) if isinstance(j, str) else int(j)
                     for j in joints], dtype=np.int64)

  def _control(self):
    if not hasattr(self, "_control_host"):
      self._control_host = self.batch.get("control")
    return self._control_host

  def set_targets(self, targets, joints=None):
    """PD targets of the joints (default all; names or indices)."""
    control = self._control()
    control[:, self._body.targets.start + self._joints(joints)] = targets
    self.batch.set("control", control)

  def set_gains(self, kp=None, kd=None, joints=None):
    control = self._control()
    index = self._joints(joints)
    if kp is not None:
      control[:, self._body.kp.start + index] = kp
    if kd is not None:
      control[:, self._body.kd.start + index] = kd
    self.batch.set("control", control)

  @property
  def targets(self):
    return self._control()[:, self._body.targets].copy()

  def base_position(self):
    return self.batch.get("state")[:, self._body.base_position].astype(np.float64)

  def base_orientation(self):
    return self.batch.get("state")[:, self._body.base_orientation].astype(np.float64)


class Coupling:
  """Robots of baked worlds in a Metamorphysics world, see the module
  documentation. Add the robots (add_robots) and the other bodies, finalize
  the world, then start(). merge_link_shapes: see ShapeCache.
  speculative_spheres: spheres (robots' feet) touch the ground from
  sphere_speculative_distance on (World.set_speculative_contacts); False
  leaves the world's setting."""

  def __init__(self, world, self_collision=False, merge_link_shapes=True,
               speculative_spheres=True, native=True, dynamic_colours=False):
    self.world = world
    self.native = bool(native)
    self.program = None  # the native program, if used
    self.groups = []
    if dynamic_colours:
      # robots of one world are coloured by their contacts in each step, so
      # that those that do not touch are solved at once
      world.set_dynamic_robot_colours(True)
    self.shapes = ShapeCache(world, merge_link_shapes)
    self._worlds = {}
    self._started = False
    world.set_self_collision(bool(self_collision))
    if speculative_spheres:
      world.set_speculative_contacts(sphere=True)

  def add_robots(self, baked, num_copies=1, origins=None, spacing=None,
                 columns=None, worlds=None, friction=1., link_mass=1.,
                 visual_hulls=True, mesh_pieces=False):
    """Adds num_copies copies of the robots of a baked world. origins: their
    positions (num_copies, 3), default a grid of the given spacing around the
    origin. worlds: the world of each copy for the pair filter (default
    0, 1, ...; -1: collides with all). Robots of one world are solved one
    after the other (colours), robots of different worlds at once; dynamic
    bodies that robots touch should be in their world (set_body_world).
    friction: of the links, multiplied with the other body's in contacts.
    visual_hulls: links without collision shapes get the convex hulls of
    their visual meshes. mesh_pieces: see link_shapes.
    link_mass: the mass the link bodies get in Metamorphysics (only so that
    its narrowphase sees them as moving; the robot's dynamics are the
    kernels')."""
    if self._started:
      raise RuntimeError("add the robots before start()")
    if origins is None:
      origins = grid_origins(num_copies, 2. if spacing is None else spacing,
                             columns)
    if worlds is None:
      worlds = np.arange(num_copies)
    group = RobotGroup(self, baked, num_copies, origins, worlds, friction,
                       link_mass, visual_hulls, mesh_pieces)
    if self.groups and abs(group.frame_dt - self.frame_dt) > 1e-12 or (
        self.groups and group.baked.substeps != self.substeps):
      raise ValueError("all robots need the same dt and substeps")
    self.groups.append(group)
    return group

  @property
  def substeps(self):
    return self.groups[0].baked.substeps

  @property
  def frame_dt(self):
    """The time step of the Metamorphysics world: the robots' dt times their
    substeps, which are Metamorphysics' sub-steps."""
    return self.groups[0].frame_dt

  def _body_world(self, body, world):
    self._worlds[int(body)] = int(world)

  def set_body_world(self, body, world):
    """Puts a body (not a robot link) into a world of the pair filter: it
    collides only with bodies of that world and of world -1 (the default)."""
    self._body_world(body, world)
    if self._started:
      self._apply_worlds()

  def _apply_worlds(self):
    n = max(self._worlds) + 1 if self._worlds else 0
    worlds = np.full(n, -1, dtype=np.int32)
    for b, w in self._worlds.items():
      worlds[b] = w
    self.world.set_body_worlds(worlds)

  def start(self):
    """Registers the robots with the world (after world.finalize()), sets the
    sub-steps and moves the link bodies to the robots' links."""
    if not self.groups:
      raise RuntimeError("no robots")
    # Robots solved at the same time must not touch the same body: robots of
    # a world get colours 0, 1, ..., a robot of world -1 (all worlds) a colour
    # of its own.
    used = {}
    serial = sum(g.num_copies * len(g.baked.bodies) for g in self.groups
                 if (g.worlds < 0).any())
    counter = [0]

    def colours(w):
      if w < 0:
        counter[0] += 1
        return counter[0] - 1
      used[w] = used.get(w, -1) + 1
      return serial + used[w]

    for g in self.groups:
      g._start(colours)
    self._apply_worlds()
    self.world.set_pgs(substeps=self.substeps)
    batch = self.groups[0].batch._batch
    if (self.native and len(self.groups) == 1 and hasattr(batch, "program") and
        hasattr(self.world, "set_articulation_native_callback")):
      self.program = batch.program(self.groups[0].program_events())
      self.world.set_articulation_native_callback(self.program.function, self.program.context)
    else:
      self.world.set_articulation_callback(self._on_event)
    self._started = True
    self.sync()

  def _on_event(self, event, substep):
    for g in self.groups:
      g.on_event(event, substep)

  def sync(self):
    """Moves the link bodies to the robots' link poses, after reset()."""
    for g in self.groups:
      g.batch._batch.launch("links")
    self.world.sync_articulations()

  def step(self, num_frames=1):
    """Advances the world (and the robots) by num_frames frames of
    frame_dt."""
    for _ in range(num_frames):
      self.world.step(self.frame_dt)
