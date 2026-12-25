"""SplitWorld: one scene simulated on several GPUs, split in space - what World(device=[0, 1]), "cuda:0,1" or "all"
runs on (world_frontend.py). Part of the module like world_frontend.py: it runs in the module's namespace when the
module is imported, before world_frontend.py, so its names are the module's (NativeWorld, SplitStep, copy_device...).

Until finalize() it only records what it is asked: shapes, configuration, bodies and joints; after it, the robots
(add_robot_model, add_robot_group: robots.py's Coupling.start registers them then) and their setup. The scene is
split at the first step or query: it is cut into slabs along x, one per GPU, with the cuts at quantiles of the
dynamic bodies' x so every GPU has about as many. Each GPU runs an ordinary NativeWorld holding:

  * every static body (the ground),
  * the dynamic bodies of its own slab,
  * a halo: copies of the neighbouring slab's bodies within `halo` of the cut,
  * its own robots, and copies of the neighbouring slab's robots that come within `halo` of the cut,

replays the recorded calls on it, and adds its bodies and robots. After every step the bodies near a cut - present
in both neighbouring worlds - are exchanged: whichever world owns a body, by which side of the cut it is on now, is
authoritative, and its record overwrites the other world's copy. So at the start of each step both GPUs hold
identical copies of everything near the seam.

  * Bodies can cross a cut: the other GPU already simulates a copy, with its contacts and warm-start history, so a
    change of owner only changes which copy is kept. Nothing jumps.
  * Each GPU is deterministic and so is the exchange, so runs are repeatable.
  * The seam is coupled once per step rather than after every solver pass, so it is slightly softer than the rest -
    not bit-identical to one GPU. The halo is about two bodies deep so the outermost copies, which miss their far
    neighbours, are not in contact with the bodies that count.
  * Bodies joined by a joint form a group that stays on one GPU (joints cannot span GPUs); its bodies near a cut
    are still copied across so the neighbour's bodies collide with them, but the group's own GPU is authoritative.
  * A robot (articulation) stays with the GPU of the slab its links start in. A neighbour that copies it simulates
    the copy - so that its own bodies and robots touch it - and after every step the owner's state (q and qd)
    replaces the copy's and the copy's links follow. Robots that travel far from where they start keep their GPU.
  * Bodies are not added or removed after the split, so a body far from a cut that ends up near it (a box flying
    across) has no copy on the other side. Those are counted (count_strays) and reported, not handled.

A step is one C++ call (SplitStep, split_step.inc): it enqueues every GPU's step and the seam and robot exchanges on
the worlds' streams, ordered between the GPUs by CUDA events, and returns without waiting for a GPU - no Python and
no host wait per step, so the host runs ahead while the GPUs work. In the exchange each side of a cut copies the
other's band - directly, over NVLink or PCIe peer-to-peer, where the two GPUs have peer access (enabled when the
scene is split; peer_to_peer=False stages the copies through the host) - and a kernel keeps each record from its
owner; both sides do it alike, so they end with the same records. A seam band is a small part of the scene, a few
MB per step.

Bodies, joints and robots are numbered in creation order, as in a single world, whatever GPU they end up on, and the
queries (positions, states, raycast, robot arrays) answer in those numbers. Not supported, because they drive the
collision stages or raw device buffers of one world: the stage API (compute_*, solve_and_integrate, solve_joints),
*_ptr properties and robot_array_ptr, contact filters, robot visuals and inverse kinematics - those raise an
AttributeError naming the call.
"""

import numpy as _np


class _NotOnSplitWorld(AttributeError, NotImplementedError):
    """A World call a scene split across GPUs does not have (hasattr() is False for it)."""


#   b4_RigidBodyData's layout: bytes per record, float index of x, of the quaternion, of the velocities
def _record_layout():
    layout = struct_layout["b4_RigidBodyData"]
    return (layout["size"], layout["pos"] // 4, layout["quat"] // 4, layout["linVel"] // 4, layout["angVel"] // 4)


def _shape_radius(method, args, kwargs, shapes):
    """A bound on how far a shape reaches from its centre, for the halo."""
    try:
        if method == "register_box_shape":
            return float(_np.linalg.norm(args[:3]))
        if method == "register_sphere_shape":
            return float(args[0])
        if method == "register_capsule_shape":
            return float(args[0] if args else kwargs["radius"]) + float(
                args[1] if len(args) > 1 else kwargs.get("half_height", 0.0))
        if method == "register_convex_hull_shape":
            v = _np.asarray(args[0], _np.float64)
            v = v.reshape(-1, 4 if v.ndim > 1 and v.shape[-1] == 4 else 3)[:, :3]
            scale = _np.asarray(args[1] if len(args) > 1 else kwargs.get("scaling", [1, 1, 1]), _np.float64)
            return float(_np.linalg.norm(v * scale, axis=1).max())
        if method == "register_concave_mesh_shape":
            v = _np.asarray(args[0], _np.float64).reshape(-1, 3)
            scale = _np.asarray(args[2] if len(args) > 2 else kwargs.get("scaling", [1, 1, 1]), _np.float64)
            return float(_np.linalg.norm(v * scale, axis=1).max())
        if method == "register_compound_shape":
            r = 0.0
            for child in args[0]:
                r = max(r, shapes[int(child[0])] + float(_np.linalg.norm(child[1])))
            return r
    except Exception:  # noqa: BLE001 - a radius is only an estimate
        pass
    return 0.0


#   Attributes the split makes: asking for one splits a finalized scene.
_SPLIT_ATTRIBUTES = frozenset("""
    cuts assign members seams interior_masks local_index num_global halo peers strays robot_copies
""".split())
#   NativeWorld calls of every GPU's world, the results summed (dicts of counts) or listed per GPU.
_SUMMED = frozenset(("cuda_graph_stats", "dropped_counts"))
_PER_GPU = frozenset(("robot_colour_stats", "articulation_stats"))
#   Calls of one world's robots that a split world does not take (hasattr() is False for them): robot visuals (draw
#   the link bodies instead), inverse kinematics.
_NOT_SPLIT = frozenset(("set_robot_visuals", "sync_robot_visuals_to_vbo", "solve_robot_ik"))


class SplitWorld:
    """One scene on several GPUs, split along x (see the module's world_split.py); World(device=[...]) makes one.

    devices: the CUDA devices, at least two. peer_to_peer: enable peer access between them (else seam bands travel
    through the host). halo: the depth of the band copied on each side of a cut (default: about two bodies, from
    the shapes registered). report: print how the GPUs are linked when the scene is split. The other keyword
    arguments are NativeWorld's, for every GPU's world (max_bodies is the scene's)."""

    def __init__(self, devices, peer_to_peer=True, halo=None, report=False, **world_kwargs):
        self.devices = list(devices)
        if len(self.devices) < 2:
            raise ValueError("SplitWorld needs at least two devices; use a World for one")
        self.gl_device = None
        self._peer_to_peer = peer_to_peer
        self._halo = halo
        self._report = report
        self._kwargs = world_kwargs
        self._calls = []          # configuration and shape registration, in order
        self._shapes = []         # bounding radius per registered shape
        self._bodies = []         # per body: (mass, position, orientation, shape, kind, extra)
        self._bulk = []           # arrays of add_bodies calls
        self._joints = []         # dict(method, args, kwargs, bodies, local={world: uid})
        self._joint_calls = []    # (method, args, kwargs) on joints, replayed in order after they exist
        self._robot_models = []   # (args, kwargs) of add_robot_model, for every GPU's world
        self._robot_groups = []   # dict(model, links (copies, links) global bodies or -1, colours, origins)
        self._late = []           # (method, args, kwargs) after finalize(), replayed in order once split
        self._finalized = False   # finalize() was called
        self._split = False       # the GPUs' worlds exist
        self._worlds = []
        self._stepper = None
        #   Collidables (shapes) are allocated from the body capacity, so the probe keeps the caller's.
        self._probe = NativeWorld(device=self.devices[0], **world_kwargs)

    # --- recording ------------------------------------------------------------------------------

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _SPLIT_ATTRIBUTES:
            if not self._finalized:
                raise AttributeError("%s: the scene is split by its first step or query after finalize()" % name)
            self._ensure_split()
            return object.__getattribute__(self, name)
        if name in _NOT_SPLIT:
            raise _NotOnSplitWorld("World.%s is not available on a scene split across GPUs; run it on one GPU" % name)
        if name.startswith("register_"):
            def register(*args, **kwargs):
                self._require_building(name)
                handle = getattr(self._probe, name)(*args, **kwargs)
                if handle != len(self._shapes):
                    raise RuntimeError("shape handles are expected to be consecutive")
                self._calls.append((name, args, kwargs))
                self._shapes.append(_shape_radius(name, args, kwargs, self._shapes))
                return handle
            return register
        if name.startswith("set_"):
            def setter(*args, **kwargs):
                if self._split:
                    result = None
                    for w in self._worlds:
                        result = getattr(w, name)(*args, **kwargs)
                    return result
                if self._finalized:
                    self._late.append((name, args, kwargs))
                    return None
                self._calls.append((name, args, kwargs))
                return getattr(self._probe, name)(*args, **kwargs)
            return setter
        if name.startswith("get_") or name == "describe_solver":
            def getter(*args, **kwargs):
                self._ensure_split()
                return getattr(self._worlds[0] if self._split else self._probe, name)(*args, **kwargs)
            return getter
        if name in _SUMMED or name in _PER_GPU:
            def gathered(*args, **kwargs):
                self._ensure_split()
                if not self._split:
                    return getattr(self._probe, name)(*args, **kwargs)
                results = [getattr(w, name)(*args, **kwargs) for w in self._worlds]
                if name in _PER_GPU:
                    return results
                total = {}
                for r in results:
                    for key, value in r.items():
                        total[key] = total.get(key, 0) + value
                return total
            return gathered
        if name in ("write_all_instances_to_gpu", "clear_robot_pick"):
            def each(*args, **kwargs):
                for w in self.worlds:
                    getattr(w, name)(*args, **kwargs)
            return each
        raise _NotOnSplitWorld(
            "World.%s is not available on a scene split across GPUs (it drives the collision stages or raw device "
            "buffers of one world); run it on one GPU" % name)

    def _require_building(self, what):
        if self._finalized:
            raise RuntimeError("%s must be called before finalize() on a scene split across GPUs" % what)

    def _record_late(self, method, args, kwargs=None):
        """Before the split, a call after finalize() is kept for it: True. After it: False (make the call)."""
        if self._split:
            return False
        if not self._finalized:
            raise RuntimeError("%s needs finalize() first" % method)
        self._late.append((method, args, kwargs or {}))
        return True

    def add_body(self, mass, position, orientation=(0.0, 0.0, 0.0, 1.0), shape=0, **kwargs):
        self._require_building("add_body")
        self._bodies.append((float(mass), tuple(float(v) for v in position), tuple(float(v) for v in orientation),
                             int(shape), "single", kwargs))
        return len(self._bodies) - 1

    def add_bodies(self, mass, position, orientation, shape, friction, local_inertia=()):
        self._require_building("add_bodies")
        mass = _np.asarray(mass, _np.float32).reshape(-1)
        n = len(mass)
        chunk = dict(mass=mass, position=_np.asarray(position, _np.float32).reshape(n, 3),
                     orientation=_np.asarray(orientation, _np.float32).reshape(n, 4),
                     shape=_np.asarray(shape, _np.int32).reshape(-1),
                     friction=_np.asarray(friction, _np.float32).reshape(-1),
                     inertia=_np.asarray(local_inertia, _np.float32).reshape(-1, 3) if len(local_inertia) else None)
        self._bulk.append(chunk)
        first = len(self._bodies)
        for row in range(n):
            self._bodies.append((float(mass[row]), None, None, int(chunk["shape"][row]), "bulk",
                                 (len(self._bulk) - 1, row)))
        return first

    def create_point2point_constraint(self, *args, **kwargs):
        return self._joint("create_point2point_constraint", args, kwargs)

    def create_hinge_constraint(self, *args, **kwargs):
        return self._joint("create_hinge_constraint", args, kwargs)

    def create_slider_constraint(self, *args, **kwargs):
        return self._joint("create_slider_constraint", args, kwargs)

    def create_fixed_constraint(self, *args, **kwargs):
        return self._joint("create_fixed_constraint", args, kwargs)

    def create_distance_constraint(self, *args, **kwargs):
        return self._joint("create_distance_constraint", args, kwargs)

    def _joint(self, method, args, kwargs):
        uid = len(self._joints)
        a, b = int(args[0]), int(args[1])
        self._joints.append(dict(method=method, args=args, kwargs=kwargs, bodies=(a, b), local={}, removed=False))
        if self._split:
            self._create_joint(uid)
        return uid

    def _create_joint(self, uid):
        """In every world that holds both bodies: a body near a cut has a copy on each side, and whichever GPU owns
        it during a step, it is pulled the same way (a grab), also after it crosses the cut."""
        j = self._joints[uid]
        if j["removed"]:
            return
        a, b = j["bodies"]
        for i, w in enumerate(self._worlds):
            la, lb = self.local_index[i][a], self.local_index[i][b]
            if la >= 0 and lb >= 0:
                local_args = (int(la), int(lb)) + tuple(j["args"][2:])
                j["local"][i] = getattr(w, j["method"])(*local_args, **j["kwargs"])

    # --- robots (robots.py's Coupling; global robot rows of each group) ------------------------------

    def add_robot_model(self, *args, **kwargs):
        """As World.add_robot_model, for every GPU's world: the model's index."""
        self._robot_models.append((args, kwargs))
        index = len(self._robot_models) - 1
        if self._split:
            for w in self._worlds:
                if w.add_robot_model(*args, **kwargs) != index:
                    raise RuntimeError("robot models are expected to have the same indices on every GPU")
        return index

    def add_robot_group(self, model, link_bodies, colours, origins):
        """As World.add_robot_group (link_bodies: global body ids), before the scene is split - its first step or
        query: each robot goes to the GPU of the slab its links are in, with copies on a neighbour it comes close
        to. The group's index."""
        if self._split:
            raise RuntimeError("add_robot_group: robots are added before a split world's first step or query")
        links = _np.asarray(link_bodies, _np.int64)
        links = links.reshape(len(links), -1)
        count = len(links)
        self._robot_groups.append(dict(
            model=int(model), links=links, colours=_np.asarray(colours, _np.int32).reshape(count),
            origins=_np.asarray(origins, _np.float32).reshape(count, 3)))
        return len(self._robot_groups) - 1

    def _robot_rows(self, group):
        """Per GPU's world: (its group index, the global rows it holds, which of those it owns), or None."""
        self._ensure_split()
        if not 0 <= group < len(self._robot_groups):
            raise IndexError("no robot group %d" % group)
        return self._robot_plan[group]

    def set_robot_array(self, group, name, values):
        """As World.set_robot_array, with a row per robot of the group: every GPU's copy of a robot gets its row."""
        if self._record_late("set_robot_array", (group, name, _np.array(values, _np.float32))):
            return
        count = len(self._robot_groups[group]["links"])
        values = _np.asarray(values, _np.float32).reshape(count, -1)
        for w, part in zip(self._worlds, self._robot_rows(group)):
            if part is not None:
                w.set_robot_array(part[0], name, _np.ascontiguousarray(values[part[1]]))

    def get_robot_array(self, group, name):
        """As World.get_robot_array: (robots, per robot), each row from the GPU that owns the robot."""
        out = None
        for w, part in zip(self.worlds, self._robot_rows(group)):
            if part is None:
                continue
            local = _np.asarray(w.get_robot_array(part[0], name))
            local = local.reshape(len(part[1]), -1)
            if out is None:
                out = _np.zeros((len(self._robot_groups[group]["links"]), local.shape[1]), _np.float32)
            out[part[1][part[2]]] = local[part[2]]
        return out

    def robot_group_info(self, group):
        for w, part in zip(self.worlds, self._robot_rows(group)):
            if part is not None:
                info = dict(w.robot_group_info(part[0]))
                info["count"] = len(self._robot_groups[group]["links"])
                return info
        raise IndexError("no robot group %d" % group)

    def set_robot_trajectory(self, group, *args, **kwargs):
        if self._record_late("set_robot_trajectory", (group,) + args, kwargs):
            return
        for w, part in zip(self._worlds, self._robot_rows(group)):
            if part is not None:
                w.set_robot_trajectory(part[0], *args, **kwargs)

    def clear_robot_trajectory(self, group):
        if self._record_late("clear_robot_trajectory", (group,)):
            return
        for w, part in zip(self._worlds, self._robot_rows(group)):
            if part is not None:
                w.clear_robot_trajectory(part[0])

    def set_robot_pick(self, group, copy, link, *args, **kwargs):
        """As World.set_robot_pick, on the GPU that owns the robot (its copies follow it)."""
        for i, (w, part) in enumerate(zip(self.worlds, self._robot_rows(group))):
            if part is not None and int(self._robot_owner[group][copy]) == i:
                row = int(_np.searchsorted(part[1], copy))
                return w.set_robot_pick(part[0], row, link, *args, **kwargs)

    def sync_articulations(self):
        if self._record_late("sync_articulations", ()):
            return
        for w in self._worlds:
            w.sync_articulations()

    @property
    def robot_time(self):
        self._ensure_split()
        return (self._worlds[0] if self._split else self._probe).robot_time

    def set_body_worlds(self, worlds):
        """As World.set_body_worlds, an entry per global body (bodies past the array: -1)."""
        worlds = _np.asarray(worlds, _np.int32).reshape(-1)
        if self._record_late("set_body_worlds", (worlds.copy(),)):
            return
        for w, members in zip(self._worlds, self.members):
            local = _np.full(len(members), -1, _np.int32)
            inside = members < len(worlds)
            local[inside] = worlds[members[inside]]
            w.set_body_worlds(local)

    def set_body_speculative(self, bodies, reach):
        """As World.set_body_speculative, in global body numbers: on every GPU that has the body (or a copy of it)."""
        if self._record_late("set_body_speculative", (bodies, reach)):
            return
        ids = [int(bodies)] if isinstance(bodies, (int, _np.integer)) else [int(b) for b in bodies]
        each = reach is not None and not isinstance(reach, bool) and _np.ndim(reach) > 0
        values = list(reach) if each else [reach] * len(ids)
        if len(values) != len(ids):
            raise ValueError("set_body_speculative: one reach, or one per body")
        for i, w in enumerate(self._worlds):
            local = [(int(self.local_index[i][b]), r) for b, r in zip(ids, values) if self.local_index[i][b] >= 0]
            if local:
                w.set_body_speculative([b for b, _ in local], [r for _, r in local])

    def get_body_speculative(self, bodies=None):
        """As World.get_body_speculative, in global body numbers (a body's own GPU's)."""
        self._ensure_split()
        ids = range(self.num_global) if bodies is None else (
            [int(bodies)] if isinstance(bodies, (int, _np.integer)) else [int(b) for b in bodies])
        out = _np.full(len(ids), _np.nan, _np.float32)
        for k, b in enumerate(ids):
            for i, w in enumerate(self._worlds):
                local = self.local_index[i][b]
                if local >= 0:
                    out[k] = w.get_body_speculative(int(local))[0]
                    break
        return out

    def set_body_world(self, body, world):
        if self._record_late("set_body_world", (body, world)):
            return
        for i, w in enumerate(self._worlds):
            local = self.local_index[i][body]
            if local >= 0:
                w.set_body_world(int(local), world)

    # --- the split ----------------------------------------------------------------------------------

    def finalize(self):
        """Closes the scene: what follows sets up robots or steps it. The scene is split across the GPUs at its first
        step or query."""
        self._require_building("finalize")
        self._finalized = True

    def _ensure_split(self):
        if self._finalized and not self._split:
            self._split_scene()

    @property
    def worlds(self):
        """Every GPU's NativeWorld (the scene is split first, if it is finalized)."""
        self._ensure_split()
        return self._worlds

    def _split_scene(self):
        record, pos_at = _record_layout()[:2]
        self._record, self._pos_at = record, pos_at
        del self._probe  # (its memory, before the GPUs' worlds take theirs)
        k = len(self.devices)
        n = len(self._bodies)
        mass = _np.array([b[0] for b in self._bodies], _np.float64)
        position = _np.zeros((n, 3), _np.float64)
        for gid, b in enumerate(self._bodies):
            if b[4] == "single":
                position[gid] = b[1]
            else:
                chunk, row = b[5]
                position[gid] = self._bulk[chunk]["position"][row]
        radius = _np.array([self._shapes[b[3]] if b[3] < len(self._shapes) else 0.0 for b in self._bodies])
        dynamic = mass != 0.0
        dyn = _np.nonzero(dynamic)[0]
        statics = _np.nonzero(~dynamic)[0]
        if len(dyn) < 2 * k:
            raise ValueError("too few dynamic bodies (%d) to split across %d GPUs" % (len(dyn), k))
        halo = self._halo if self._halo is not None else max(4.0 * float(radius[dyn].max()) + 0.2, 1.0)
        self.halo = halo

        #   Robots: their link bodies (with a mass, as robots.py adds them) go with them.
        link = _np.zeros(n, bool)
        robots = []  # (group, row, link bodies)
        for g, group in enumerate(self._robot_groups):
            for r, row in enumerate(group["links"]):
                bodies = row[row >= 0]
                if (bodies >= n).any() or not dynamic[bodies].all() or link[bodies].any():
                    raise ValueError("robot %d of group %d: its link bodies must be dynamic bodies of the world, of "
                                     "no other robot" % (r, g))
                link[bodies] = True
                robots.append((g, r, bodies))

        #   Bodies joined to another dynamic body stay together: union-find over the joints.
        parent = _np.arange(n)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        jointed = _np.zeros(n, bool)
        for j in self._joints:
            a, b = j["bodies"]
            if dynamic[a] and dynamic[b] and not link[a] and not link[b]:
                parent[find(a)] = find(b)
                jointed[a] = jointed[b] = True
        x = position[dyn, 0]
        self.cuts = [float(_np.quantile(x, (i + 1) / k)) for i in range(k - 1)]
        bounds = [-_np.inf] + self.cuts + [_np.inf]
        for i in range(k):
            if bounds[i + 1] - bounds[i] <= 2 * halo:
                raise ValueError("slab %d is %.1f wide, not more than twice the halo (%.1f): too many GPUs for a "
                                 "scene this narrow" % (i, bounds[i + 1] - bounds[i], halo))
        slab = _np.searchsorted(self.cuts, position[:, 0], side="right")  # world of each body by its x
        assign = _np.where(dynamic, slab, -1)
        if jointed.any():
            roots = _np.array([find(g) for g in range(n)])
            for root in _np.unique(roots[jointed]):
                group = _np.nonzero((roots == root) & dynamic)[0]
                assign[group] = int(_np.searchsorted(self.cuts, position[group, 0].mean(), side="right"))
        #   A robot: the slab of its links' centre, and copies on a neighbour whose cut it comes within the halo of.
        holders = [[[] for _ in self._robot_groups] for _ in range(k)]  # per world, per group: global rows
        self._robot_owner = [_np.zeros(len(group["links"]), _np.int64) for group in self._robot_groups]
        for g, r, bodies in robots:
            centre = position[bodies].mean(axis=0)
            reach = float((_np.linalg.norm(position[bodies] - centre, axis=1) + radius[bodies]).max())
            owner = int(_np.searchsorted(self.cuts, centre[0], side="right"))
            assign[bodies] = owner
            self._robot_owner[g][r] = owner
            holders[owner][g].append(r)
            if owner > 0 and centre[0] - self.cuts[owner - 1] < halo + reach:
                holders[owner - 1][g].append(r)
            if owner < k - 1 and self.cuts[owner] - centre[0] < halo + reach:
                holders[owner + 1][g].append(r)
        self.assign = assign

        #   Per world: statics, then [shared with the left neighbour], [own interior], [shared with the right
        #   neighbour], then the links of its robots and of its copies of the neighbours' (by group, row); shared
        #   blocks in global-id order on both sides, so a seam's band is one contiguous range in each of its two
        #   worlds.
        rigid = dyn[~link[dyn]]
        shared = [rigid[_np.abs(position[rigid, 0] - c) < halo] for c in self.cuts]
        empty = _np.zeros(0, _np.int64)
        self.members, self.interior_masks, right_starts = [], [], []
        for i in range(k):
            own = rigid[assign[rigid] == i]
            left = shared[i - 1] if i > 0 else empty
            right = shared[i] if i < k - 1 else empty
            interior = _np.setdiff1d(own, _np.concatenate([left, right]))
            robot_links = [self._robot_groups[g]["links"][sorted(rows)].reshape(-1)
                           for g, rows in enumerate(holders[i]) if rows]
            robot_links = _np.concatenate(robot_links) if robot_links else empty
            robot_links = robot_links[robot_links >= 0]
            self.members.append(_np.concatenate([statics, left, interior, right, robot_links]).astype(_np.int64))
            mask = _np.zeros(len(self.members[i]), bool)
            mask[len(statics) + len(left):len(statics) + len(left) + len(interior)] = True
            self.interior_masks.append(mask)
            right_starts.append(len(statics) + len(left) + len(interior))
        self.seams = [(s, s + 1, right_starts[s], len(statics), len(shared[s])) for s in range(k - 1)]
        self.local_index = []
        for m in self.members:
            lookup = _np.full(n, -1, _np.int64)
            lookup[m] = _np.arange(len(m))
            self.local_index.append(lookup)
        self.num_global = n

        #   One world per GPU: configuration, shapes, its bodies in member order, its joints, its robots.
        for i, device in enumerate(self.devices):
            kwargs = dict(self._kwargs)
            kwargs["max_bodies"] = max(len(self.members[i]), len(self._shapes)) + 16
            if kwargs.get("max_compound_pairs"):
                #   (a capacity for the scene's bodies: a world needs its share, with room to spare)
                share = 1.25 * len(self.members[i]) / max(n, 1)
                kwargs["max_compound_pairs"] = min(int(kwargs["max_compound_pairs"]),
                                                   max(1 << 20, int(kwargs["max_compound_pairs"] * share)))
            w = NativeWorld(device=device, **kwargs)
            for name, args, kw in self._calls:
                getattr(w, name)(*args, **kw)
            self._add_bodies(w, self.members[i])
            self._worlds.append(w)
        self._split = True
        for uid in range(len(self._joints)):
            self._create_joint(uid)
        for method, args, kwargs in self._joint_calls:
            self._apply_joint_call(method, args, kwargs)
        for w in self._worlds:
            w.finalize()
        self._robot_plan = [[None] * k for _ in self._robot_groups]
        for w in self._worlds:
            for args, kwargs in self._robot_models:
                w.add_robot_model(*args, **kwargs)
        for g, group in enumerate(self._robot_groups):
            for i, w in enumerate(self._worlds):
                rows = _np.array(sorted(holders[i][g]), _np.int64)
                if not len(rows):
                    continue
                links = group["links"][rows]
                local = _np.where(links >= 0, self.local_index[i][_np.maximum(links, 0)], -1).astype(_np.int32)
                index = w.add_robot_group(group["model"], local, group["colours"][rows], group["origins"][rows])
                self._robot_plan[g][i] = (index, rows, self._robot_owner[g][rows] == i)

        self.peers = (enable_peer_access if self._peer_to_peer else disable_peer_access)(self.devices)
        if self._report:
            print(self.describe_peers(), flush=True)
        #   Who owns each seam body (as the left world sees it): the side of the cut it starts on, unless it belongs
        #   to a jointed group.
        owners = []
        for s in range(len(self.seams)):
            ids = shared[s]
            owns = _np.where(position[ids, 0] < self.cuts[s], 1, 0).astype(_np.uint8)
            pinned = jointed[ids]
            owns[pinned] = 2 | (assign[ids][pinned] <= s).astype(_np.uint8)
            owners.append(owns)
        self._stepper = SplitStep(self._worlds, [tuple(int(v) for v in seam) for seam in self.seams], self.cuts,
                                  owners, record, pos_at * 4)
        #   Each robot copy gets its owner's rows: a block per receiver in the owner's send rows.
        self.robot_copies = 0
        for g in range(len(self._robot_groups)):
            plan = self._robot_plan[g]
            position_in = [{int(r): j for j, r in enumerate(p[1])} if p is not None else {} for p in plan]
            send_rows, segments, receive_rows = [[] for _ in range(k)], [[] for _ in range(k)], [[] for _ in range(k)]
            for d in range(k):
                if plan[d] is None:
                    continue
                copies = plan[d][1][~plan[d][2]]
                for s in sorted(set(int(o) for o in self._robot_owner[g][copies])):
                    theirs = copies[self._robot_owner[g][copies] == s]
                    segments[d].append((s, len(send_rows[s]), len(theirs)))
                    send_rows[s] += [position_in[s][int(r)] for r in theirs]
                    receive_rows[d] += [position_in[d][int(r)] for r in theirs]
            if any(receive_rows):
                self._stepper.add_robots([p[0] if p is not None else -1 for p in plan], send_rows, segments,
                                         receive_rows)
                self.robot_copies += sum(len(r) for r in receive_rows)
        self.strays = 0
        self._render = {}
        late, self._late = self._late, []
        for method, args, kwargs in late:
            getattr(self, method)(*args, **kwargs)

    def _add_bodies(self, w, members):
        """Add `members` (global ids) to w in that order; runs of bulk-created bodies go in together."""
        run, run_chunk = [], None

        def flush():
            nonlocal run, run_chunk
            if run:
                c = self._bulk[run_chunk]
                rows = _np.array(run)
                w.add_bodies(c["mass"][rows], c["position"][rows], c["orientation"][rows], c["shape"][rows],
                             c["friction"][rows], c["inertia"][rows] if c["inertia"] is not None else [])
            run, run_chunk = [], None

        for gid in members:
            m, p_, q, shape, kind, extra = self._bodies[gid]
            if kind == "bulk":
                chunk, row = extra
                if run_chunk not in (None, chunk):
                    flush()
                run_chunk = chunk
                run.append(row)
            else:
                flush()
                w.add_body(m, list(p_), list(q), shape, **extra)
        flush()

    # --- joints after creation ----------------------------------------------------------------------

    def _apply_joint_call(self, method, args, kwargs):
        uids = args[0] if method in ("set_hinge_motors", "set_slider_motors") else [args[0]]
        result = None
        for i, w in enumerate(self._worlds):
            sel = [(pos, self._joints[u]["local"][i]) for pos, u in enumerate(uids) if i in self._joints[u]["local"]]
            if not sel:
                continue
            if method in ("set_hinge_motors", "set_slider_motors"):
                local = [lu for _, lu in sel]
                targets = [list(args[1])[p] for p, _ in sel]
                velocities = [list(args[2])[p] for p, _ in sel]
                result = getattr(w, method)(local, targets, velocities, *args[3:], **kwargs)
            else:
                result = getattr(w, method)(sel[0][1], *args[1:], **kwargs)
        return result

    def set_hinge_motors(self, *args, **kwargs):
        return self._joint_call("set_hinge_motors", args, kwargs)

    def set_slider_motors(self, *args, **kwargs):
        return self._joint_call("set_slider_motors", args, kwargs)

    def set_constraint_enabled(self, *args, **kwargs):
        return self._joint_call("set_constraint_enabled", args, kwargs)

    def set_constraint_pivot_b(self, *args, **kwargs):
        return self._joint_call("set_constraint_pivot_b", args, kwargs)

    def set_joint_solver(self, *args, **kwargs):
        return self._joint_call("set_joint_solver", args, kwargs)

    def remove_constraint(self, uid):
        for i, lu in list(self._joints[uid]["local"].items()):
            self._worlds[i].remove_constraint(lu)
        self._joints[uid]["local"] = {}
        self._joints[uid]["removed"] = True

    def _joint_call(self, method, args, kwargs):
        if not self._split:
            self._joint_calls.append((method, args, kwargs))
            return True
        return self._apply_joint_call(method, args, kwargs)

    # --- stepping -------------------------------------------------------------------------------------

    def step(self, dt=1 / 60):
        """Every GPU's step and the seam and robot exchanges after it, enqueued by one C++ call (SplitStep) that
        waits for no GPU; synchronize() waits for them. The first step splits the scene."""
        self._require_finalized("step")
        self._ensure_split()
        self._stepper.step(dt)

    @property
    def exchanged_bytes(self):
        """Bytes the seam exchanges have copied between the GPUs."""
        return self._stepper.exchanged_bytes if self._stepper is not None else 0

    def synchronize(self):
        """Waits for every GPU's queued steps and exchanges."""
        for w in self._worlds:
            w.synchronize()

    def _require_finalized(self, what):
        if not self._finalized:
            raise RuntimeError("%s needs the scene split: call finalize() first" % what)

    def close(self):
        """Waits for the GPUs: the world is done with (World.to() closes the world it moves from)."""
        if self._stepper is not None:
            self._stepper.synchronize()

    # --- queries (in global body ids) --------------------------------------------------------------

    @property
    def num_bodies(self):
        return len(self._bodies)

    @property
    def num_contacts(self):
        return sum(w.num_contacts for w in self.worlds)

    @property
    def num_constraints(self):
        """Joints that exist (each counted once, whichever GPUs hold a copy)."""
        if not self._split:
            return sum(1 for j in self._joints if not j["removed"])
        return sum(1 for j in self._joints if j["local"])

    @property
    def device(self):
        return self.devices[0]

    def global_records(self):
        """(num_bodies, record floats) body records in global order, each from the GPU it started on (statics:
        the first). Seam bodies are identical in both worlds after the exchange, and so are a robot's links and
        their copies', so any copy would do."""
        self._require_finalized("global_records")
        worlds = self.worlds
        record = self._record
        out = _np.zeros((self.num_global, record // 4), _np.float32)
        for i, w in enumerate(worlds):
            rec = _np.frombuffer(download_device(w.bodies_ptr, w.num_bodies * record), _np.float32)
            members = self.members[i]
            mine = (self.assign[members] == i) | ((self.assign[members] < 0) & (i == 0))
            out[members[mine]] = rec.reshape(w.num_bodies, record // 4)[mine]
        return out

    def get_positions(self):
        """Flat x, y, z per body in creation order, as a list like World.get_positions()."""
        _, pos_at, _, _, _ = _record_layout()
        return self.global_records()[:, pos_at:pos_at + 3].reshape(-1).astype(_np.float64).tolist()

    def get_orientations(self):
        _, _, quat_at, _, _ = _record_layout()
        return self.global_records()[:, quat_at:quat_at + 4].reshape(-1).astype(_np.float64).tolist()

    def get_linear_velocities(self):
        _, _, _, lin_at, _ = _record_layout()
        return self.global_records()[:, lin_at:lin_at + 3].reshape(-1).astype(_np.float64).tolist()

    def get_angular_velocities(self):
        _, _, _, _, ang_at = _record_layout()
        return self.global_records()[:, ang_at:ang_at + 3].reshape(-1).astype(_np.float64).tolist()

    def get_body_states(self):
        """Every body's position, quaternion, linear and angular velocity, [num_bodies, 13] float32 in global order,
        as World.get_body_states."""
        _, pos_at, quat_at, lin_at, ang_at = _record_layout()
        r = self.global_records()
        return _np.ascontiguousarray(_np.concatenate(
            [r[:, pos_at:pos_at + 3], r[:, quat_at:quat_at + 4], r[:, lin_at:lin_at + 3], r[:, ang_at:ang_at + 3]], 1))

    def set_body_states(self, states, first=0):
        """As World.set_body_states, in global ids: every copy of a body (on each GPU that holds one) gets its row."""
        self._require_finalized("set_body_states")
        states = _np.asarray(states, _np.float32).reshape(-1, 13)
        last = first + len(states)
        for i, w in enumerate(self.worlds):
            members = self.members[i]
            sel = (members >= first) & (members < last)
            if not sel.any():
                continue
            current = _np.array(w.get_body_states(), _np.float32)
            current[sel] = states[members[sel] - first]
            w.set_body_states(current, 0)

    def describe(self):
        if not self._finalized:
            return "%d GPUs (%s), not split yet" % (len(self.devices), ", ".join(map(str, self.devices)))
        self._ensure_split()
        sizes = ", ".join("GPU %d: %d bodies" % (d, len(m)) for d, m in zip(self.devices, self.members))
        bands = ", ".join("%d" % n for (_, _, _, _, n) in self.seams)
        robots = ""
        if self._robot_groups:
            robots = "; %d robots, %d copies near the cuts" % (
                sum(len(g["links"]) for g in self._robot_groups), self.robot_copies)
        return ("%d GPUs split along x at %s (halo %.1f): %s; seam bands %s bodies%s"
                % (len(self._worlds), ", ".join("%.1f" % c for c in self.cuts), self.halo, sizes, bands, robots))

    def describe_solver(self):
        self._ensure_split()
        world = self._worlds[0] if self._split else self._probe
        return "%d GPUs, %s" % (len(self.devices), world.describe_solver())

    def describe_peers(self):
        """One line for every pair of GPUs: whether they are linked by NVLink, and how the seam bands travel."""
        lines = []
        for p in self.peers:
            a, b = p["a"], p["b"]
            if p["kind"] == "nvlink":
                what = "NVLink (%d + %d active links)" % (max(p["nvlinks_a"], 0), max(p["nvlinks_b"], 0))
            elif p["kind"] == "pcie_p2p":
                what = "PCIe peer-to-peer (no NVLink)"
            else:
                what = "no peer access (no NVLink)"
            if p["can_access"] and p["enabled"]:
                how = "peer-to-peer copies enabled"
            elif p["can_access"]:
                how = "peer-to-peer available but %s; copies staged through the host" % (
                    "switched off" if not self._peer_to_peer else "not enabled")
            else:
                how = "seam bands staged through the host"
            lines.append("GPU %d <-> GPU %d: %s; %s" % (a, b, what, how))
        return "multi-GPU links: " + "; ".join(lines) if lines else "multi-GPU links: none"

    def count_strays(self):
        """Bodies only one world has that are now within half a halo of a cut: the neighbour has no copy of them.
        Downloads every world - occasional use."""
        record, pos_at = self._record, self._pos_at
        strays = 0
        for i, w in enumerate(self.worlds):
            rec = _np.frombuffer(download_device(w.bodies_ptr, w.num_bodies * record), _np.float32)
            x = rec.reshape(w.num_bodies, record // 4)[:, pos_at][self.interior_masks[i]]
            for c in self.cuts:
                strays += int((_np.abs(x - c) < 0.5 * self.halo).sum())
        self.strays = strays
        return strays

    def raycast(self, ray_from, ray_to):
        """The nearest hit over all GPUs' worlds, with `body` a global id."""
        best = None
        for i, w in enumerate(self.worlds):
            hit = w.raycast(ray_from, ray_to)
            if hit is not None and (best is None or hit["fraction"] < best["fraction"]):
                best = dict(hit, body=int(self.members[i][hit["body"]]))
        return best

    # --- rendering -------------------------------------------------------------------------------------

    def _resolve_gl_device(self):
        if self.gl_device is not None:
            return self.gl_device
        dev = 0
        try:
            import importlib
            gl_mod = importlib.import_module("metamorphysics.pytinyopengl3")
            if hasattr(gl_mod, "cuda_gl_devices"):
                devs = gl_mod.cuda_gl_devices()
                if devs:
                    dev = int(devs[0])
        except Exception:
            pass
        self.gl_device = dev
        return dev

    def sync_transforms_to_vbo(self, positions_ptr, orientations_ptr, first_instance=0, num_bodies=-1):
        """Body g lands on instance first_instance + g, as for a World. A world on the OpenGL device writes its
        bodies directly; the others pack theirs, copy them across (peer-to-peer where available) and the OpenGL
        device scatters them."""
        gl_dev = self._resolve_gl_device()
        count = self.num_global if num_bodies < 0 else min(num_bodies, self.num_global)
        plan = self._render.get(count)
        if plan is None:
            plan = self._render[count] = self._render_plan(count)
        for i, w in enumerate(self.worlds):
            slots, ids, packed, remote = plan[i]
            if slots is None:
                continue
            if w.device == gl_dev:
                w.sync_transforms_indexed(slots.ptr, positions_ptr, orientations_ptr, first_instance)
            else:
                w.sync_transforms_indexed(slots.ptr, packed[0].ptr, packed[1].ptr, 0)
                w.synchronize()
                n = len(self._render_ids[(count, i)])
                copy_device(remote[0].ptr, packed[0].ptr, 16 * n)
                copy_device(remote[1].ptr, packed[1].ptr, 16 * n)
                scatter_transforms(gl_dev, remote[0].ptr, remote[1].ptr, ids.ptr, positions_ptr,
                                   orientations_ptr, n, first_instance)

    def set_render_links(self, bodies, local_positions, local_orientations):
        """Instances that follow a body at a fixed offset (see World.set_render_links); link i is instance
        first_instance + i. Each link is written by the world that owns its body."""
        self._links = (_np.asarray(bodies, _np.int64), _np.asarray(local_positions, _np.float32).reshape(-1, 3),
                       _np.asarray(local_orientations, _np.float32).reshape(-1, 4))
        self._link_plan = None

    def sync_linked_transforms_to_vbo(self, positions_ptr, orientations_ptr, first_instance=0):
        if not getattr(self, "_links", None):
            return
        gl_dev = self._resolve_gl_device()
        if self._link_plan is None:
            self._link_plan = self._build_link_plan()
        for i, (w, ids, packed, remote) in enumerate(self._link_plan):
            if w is None:
                continue
            if w.device == gl_dev:
                w.sync_linked_transforms_to_vbo(positions_ptr, orientations_ptr, first_instance)
            else:
                w.sync_linked_transforms_to_vbo(packed[0].ptr, packed[1].ptr, 0)
                w.synchronize()
                n = len(self._link_ids[i])
                copy_device(remote[0].ptr, packed[0].ptr, 16 * n)
                copy_device(remote[1].ptr, packed[1].ptr, 16 * n)
                scatter_transforms(gl_dev, remote[0].ptr, remote[1].ptr, ids.ptr, positions_ptr,
                                   orientations_ptr, n, first_instance)

    def _build_link_plan(self):
        bodies, local_pos, local_orn = self._links
        owner = _np.where(self.assign[bodies] < 0, 0, self.assign[bodies])
        plan, self._link_ids = [], {}
        for i, w in enumerate(self.worlds):
            sel = _np.nonzero(owner == i)[0]
            if len(sel) == 0:
                plan.append((None, None, None, None))
                continue
            local_bodies = self.local_index[i][bodies[sel]]
            if (local_bodies < 0).any():
                raise RuntimeError("a render link's body is not on the GPU that owns it")
            if w.device == self.gl_device:
                w.set_render_links(local_bodies.astype(_np.int32), local_pos[sel], local_orn[sel], sel.astype(_np.int32))
                plan.append((w, None, None, None))
            else:
                w.set_render_links(local_bodies.astype(_np.int32), local_pos[sel], local_orn[sel],
                                   _np.arange(len(sel), dtype=_np.int32))
                ids = DeviceBuffer(4 * len(sel), device=self.gl_device)
                ids.upload(sel.astype(_np.int32))
                packed = (DeviceBuffer(16 * len(sel), device=w.device), DeviceBuffer(16 * len(sel), device=w.device))
                remote = (DeviceBuffer(16 * len(sel), device=self.gl_device),
                          DeviceBuffer(16 * len(sel), device=self.gl_device))
                self._link_ids[i] = sel
                plan.append((w, ids, packed, remote))
        return plan

    def _render_plan(self, count):
        """Per world: slot array (device int per local body), and for remote worlds the pack and landing buffers."""
        if not hasattr(self, "_render_ids"):
            self._render_ids = {}
        plan = []
        for i, w in enumerate(self.worlds):
            mine = _np.nonzero((self.assign[self.members[i]] == i) | ((self.assign[self.members[i]] < 0) & (i == 0)))[0]
            gids = self.members[i][mine]
            keep = gids < count
            mine, gids = mine[keep], gids[keep]
            if len(mine) == 0:
                plan.append((None, None, None, None))
                continue
            slots = _np.full(len(self.members[i]), -1, _np.int32)
            if w.device == self.gl_device:
                slots[mine] = gids
                buf = DeviceBuffer(slots.nbytes, device=w.device)
                buf.upload(slots)
                plan.append((buf, None, None, None))
            else:
                slots[mine] = _np.arange(len(mine), dtype=_np.int32)
                buf = DeviceBuffer(slots.nbytes, device=w.device)
                buf.upload(slots)
                idbuf = DeviceBuffer(max(4, 4 * len(mine)), device=self.gl_device)
                idbuf.upload(gids.astype(_np.int32))
                packed = (DeviceBuffer(16 * len(mine), device=w.device), DeviceBuffer(16 * len(mine), device=w.device))
                remote = (DeviceBuffer(16 * len(mine), device=self.gl_device),
                          DeviceBuffer(16 * len(mine), device=self.gl_device))
                self._render_ids[(count, i)] = gids
                plan.append((buf, idbuf, packed, remote))
        return plan
