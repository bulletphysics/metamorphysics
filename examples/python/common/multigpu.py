"""The examples' multi-GPU options: --gpus picks the devices a scene simulates on, --cpu the CPU.

A world on several GPUs is the module's: World(device=[0, 1]), "cuda:0,1" or "all" splits one scene in space
across them - a slab along x per GPU, the bodies near a cut copied to both sides and exchanged after every step
(SplitWorld, the module's world_split.py, which describes it). This file turns the options into worlds:

    add_arguments(parser)      --gpus, --no-p2p, --cpu
    configure(args)            remember them; new_world(**kwargs) then makes the World they ask for
    make_world(args, **kwargs) the same in one call
    reject_gpus(args, why)     for demos that drive the collision stages themselves: one device only

and for scenes made of independent copies (a world per GPU that never interacts), ShardedWorld: read access to
several worlds as one, and InstanceRouter, which draws them in one window.
"""


import numpy as np


class _Metamorphysics:
    """The metamorphysics module, looked up when used rather than imported with this file.

    Scripts import this file before --module-dir selects the extension (sdf_dcd.load_extension,
    dvi_robots.load_extension put their choice in sys.modules). An import here would load the installed
    module first, and the one --module-dir names would silently never be used.
    """

    def __getattr__(self, name):
        import metamorphysics
        return getattr(metamorphysics, name)


mmp = _Metamorphysics()

def parse_gpus(spec):
    """'all', '0', '1', '0,1' -> sorted list of device indices; 'cpu' -> ['cpu'] (the CPU engine)."""
    if spec.strip().lower() == "cpu":
        return ["cpu"]
    count = mmp.device_count()
    if spec.strip().lower() == "all":
        devices = list(range(count))
    else:
        devices = sorted({int(t) for t in spec.split(",") if t.strip()})
    if not devices:
        raise ValueError("--gpus: no devices given")
    bad = [d for d in devices if not 0 <= d < count]
    if bad:
        raise ValueError("--gpus: no CUDA device %s (this system has %d: 0..%d)"
                         % (",".join(map(str, bad)), count, count - 1))
    return devices


# ======================================================================================
# Worlds on the devices --gpus / --cpu name: World(device=...), split across several GPUs.
# ======================================================================================

def add_arguments(parser):
    """--gpus and --no-p2p for the demos; see make_world()."""
    parser.add_argument("--gpus", default="0",
                        help="CUDA devices that simulate: '1' runs on the second GPU, '0,1' or 'all' splits the "
                             "scene in space across them (default: 0), 'cpu' the CPU (World(device='cpu')). Scenes "
                             "with joints keep each jointed group on one GPU.")
    if not any(a.dest == "cpu" for a in parser._actions):
        parser.add_argument("--cpu", action="store_true", help="simulate on the CPU: --gpus cpu")
    parser.add_argument("--no-p2p", action="store_true",
                        help="with several GPUs: do not enable peer-to-peer (NVLink / PCIe) copies between them; "
                             "seam bands then travel through the host")


_active = {"devices": [0], "peer_to_peer": True, "broadphase": None}


def configure(args, single=None):
    """Remember --gpus / --no-p2p for new_world(); call once after parsing the arguments.

    single: why this demo cannot be split across GPUs (it drives the collision stages or an SDF collider itself).
    --gpus may then still name one device, which device() returns."""
    _active["devices"] = parse_gpus(gpus_argument(args))
    _active["peer_to_peer"] = not getattr(args, "no_p2p", False)
    if single and len(_active["devices"]) > 1:
        raise SystemExit("--gpus: this demo %s, so it cannot be split across GPUs; name one device (--gpus 1)" % single)


def device():
    """The one device of a demo that cannot be split (see configure(single=...))."""
    return _active["devices"][0]


def new_world(**world_kwargs):
    """mmp.World(**kwargs) on the device --gpus names (the CPU with --cpu), or split across several GPUs (see
    configure() and the module's world_split.py)."""
    devices = _active["devices"]
    if "broadphase" not in world_kwargs and _active.get("broadphase"):
        world_kwargs["broadphase"] = _active["broadphase"]
    return mmp.World(device=devices if len(devices) > 1 else devices[0], peer_to_peer=_active["peer_to_peer"],
                     report=True, **world_kwargs)


def gpus_argument(args):
    """--gpus, or 'cpu' with --cpu."""
    return "cpu" if getattr(args, "cpu", False) else getattr(args, "gpus", "0")


def make_world(args, **world_kwargs):
    """An mmp.World on the one GPU --gpus names (or the CPU), or split across several GPUs (the module's
    world_split.py). Both are driven the same way."""
    devices = parse_gpus(gpus_argument(args))
    bp = getattr(args, "broadphase", None) or _active.get("broadphase")
    if "broadphase" not in world_kwargs and bp:
        world_kwargs["broadphase"] = bp
    return mmp.World(device=devices if len(devices) > 1 else devices[0],
                     peer_to_peer=not getattr(args, "no_p2p", False), report=True, **world_kwargs)


def reject_gpus(args, why):
    """For demos that drive the collision stages themselves: --gpus may pick a device but cannot split them."""
    if len(parse_gpus(gpus_argument(args))) > 1:
        raise SystemExit("--gpus: %s, so it cannot be split across GPUs; name one device (--gpus 1)" % why)
    return parse_gpus(gpus_argument(args))[0]


def SplitWorld(devices, peer_to_peer=True, halo=None, report=True, **world_kwargs):
    """A scene split across GPUs: mmp.World(device=devices) - the module's SplitWorld (world_split.py)."""
    return mmp.World(device=list(devices), peer_to_peer=peer_to_peer, halo=halo, report=report, **world_kwargs)



# ======================================================================================
# Shards: scenes made of independent copies (Piper setups, SDF scene copies), one world per GPU.
# ======================================================================================

def split_evenly(items, parts):
    """`items` in `parts` contiguous chunks of nearly equal size (some may be empty if there are fewer items)."""
    items = list(items)
    base, extra = divmod(len(items), parts)
    out, start = [], 0
    for i in range(parts):
        size = base + (1 if i < extra else 0)
        out.append(items[start:start + size])
        start += size
    return out


class InstanceRouter:
    """Writes the transforms of several worlds, one per GPU, into one render instance buffer.

    slots[i]: for world i, an int per body - the instance its transform goes to (relative to the first instance),
    or -1 for a body that is not drawn. The world on the OpenGL device writes straight into the buffer; the others
    pack their bodies, copy them across (peer-to-peer where available) and the OpenGL device scatters them."""

    def __init__(self, worlds, slots, gl_device=None):
        self.worlds = list(worlds)
        self._slots = [np.asarray(s, np.int32) for s in slots]
        self.gl_device = gl_device
        self.plan = None

    def _build_plan(self):
        if self.gl_device is None:
            import viewer_sync
            self.gl_device = viewer_sync.gl_device()
        gl_device = self.gl_device
        self.plan = []
        for w, s in zip(self.worlds, self._slots):
            drawn = np.nonzero(s >= 0)[0]
            if len(drawn) == 0:
                self.plan.append(None)
            elif w.device == gl_device:
                buf = mmp.DeviceBuffer(max(4, s.nbytes), device=w.device)
                buf.upload(s)
                self.plan.append((buf, None, None, None, 0))
            else:
                compact = np.full(len(s), -1, np.int32)
                compact[drawn] = np.arange(len(drawn), dtype=np.int32)
                buf = mmp.DeviceBuffer(max(4, compact.nbytes), device=w.device)
                buf.upload(compact)
                ids = mmp.DeviceBuffer(max(4, 4 * len(drawn)), device=gl_device)
                ids.upload(s[drawn].astype(np.int32))
                packed = (mmp.DeviceBuffer(16 * len(drawn), device=w.device), mmp.DeviceBuffer(16 * len(drawn), device=w.device))
                remote = (mmp.DeviceBuffer(16 * len(drawn), device=gl_device), mmp.DeviceBuffer(16 * len(drawn), device=gl_device))
                self.plan.append((buf, ids, packed, remote, len(drawn)))

    def sync(self, positions_ptr, orientations_ptr, first_instance=0):
        if self.plan is None:
            self._build_plan()
        mmp.set_device(self.gl_device)  # the instance buffer is mapped on the OpenGL device
        for w, entry in zip(self.worlds, self.plan):
            if entry is None:
                continue
            slots, ids, packed, remote, n = entry
            if ids is None:
                w.sync_transforms_indexed(slots.ptr, positions_ptr, orientations_ptr, first_instance)
            else:
                w.sync_transforms_indexed(slots.ptr, packed[0].ptr, packed[1].ptr, 0)
                w.synchronize()
                mmp.copy_device(remote[0].ptr, packed[0].ptr, 16 * n)
                mmp.copy_device(remote[1].ptr, packed[1].ptr, 16 * n)
                mmp.scatter_transforms(self.gl_device, remote[0].ptr, remote[1].ptr, ids.ptr, positions_ptr,
                                       orientations_ptr, n, first_instance)


class ShardedWorld:
    """Read access to several worlds, one per GPU, as one: global body id = the shard's offset + its local id.
    Used for diagnostics and picking; the shards never interact."""

    def __init__(self, worlds, ids=None, gl_device=None, router_slots=None):
        """ids[i]: global id of each of world i's bodies (default: consecutive, world after world). router_slots[i]:
        the render instance of each of its bodies (-1: not drawn), for sync_transforms_to_vbo()."""
        self.worlds = list(worlds)
        self.offsets = np.cumsum([0] + [w.num_bodies for w in self.worlds])
        self.ids = [np.asarray(i, np.int64) for i in ids] if ids is not None else [
            np.arange(self.offsets[k], self.offsets[k + 1]) for k in range(len(self.worlds))]
        self._total = int(sum(len(i) for i in self.ids))
        self._owner = np.zeros(self._total, np.int64)
        self._local = np.zeros(self._total, np.int64)
        for k, i in enumerate(self.ids):
            self._owner[i] = k
            self._local[i] = np.arange(len(i))
        self._router = InstanceRouter(self.worlds, router_slots, gl_device) if router_slots is not None else None
        self._constraints = {}
        self._next_uid = 0

    @property
    def num_bodies(self):
        return self._total

    def sync_transforms_to_vbo(self, positions_ptr, orientations_ptr, first_instance=0):
        self._router.sync(positions_ptr, orientations_ptr, first_instance)

    @property
    def device(self):
        return self.worlds[0].device

    def shard_of(self, body):
        return int(self._owner[body])

    def synchronize(self):
        for w in self.worlds:
            w.synchronize()

    def _gather(self, getter, width):
        out = np.zeros((self._total, width))
        for k, w in enumerate(self.worlds):
            out[self.ids[k]] = np.asarray(getattr(w, getter)()).reshape(-1, width)
        return out.reshape(-1)

    def get_positions(self):
        return self._gather("get_positions", 3)

    def get_orientations(self):
        return self._gather("get_orientations", 4)

    def describe_solver(self):
        return "%d GPUs, %s" % (len(self.worlds), self.worlds[0].describe_solver())

    @property
    def num_contacts(self):
        return sum(w.num_contacts for w in self.worlds)

    def raycast(self, ray_from, ray_to):
        best = None
        for i, w in enumerate(self.worlds):
            hit = w.raycast(ray_from, ray_to)
            if hit is not None and (best is None or hit["fraction"] < best["fraction"]):
                best = dict(hit, body=int(self.ids[i][int(hit["body"])]))
        return best

    def create_point2point_constraint(self, body_a, body_b, pivot_in_a, pivot_in_b, *args, **kwargs):
        """A grab: body_a is the dragged body, body_b the anchor (global body 0); the constraint goes to the shard
        of the dragged body, anchored to that shard's own body 0 (every shard has its floor there)."""
        i = self.shard_of(body_a)
        local_a = int(self._local[body_a])
        local_b = 0 if body_b == 0 else int(self._local[body_b])
        uid = self._next_uid
        self._next_uid += 1
        self._constraints[uid] = (i, self.worlds[i].create_point2point_constraint(local_a, local_b, pivot_in_a,
                                                                                    pivot_in_b, *args, **kwargs))
        return uid

    def set_constraint_pivot_b(self, uid, pivot_in_b):
        i, local = self._constraints[uid]
        return self.worlds[i].set_constraint_pivot_b(local, pivot_in_b)

    def remove_constraint(self, uid):
        i, local = self._constraints.pop(uid)
        self.worlds[i].remove_constraint(local)

    def write_all_instances_to_gpu(self):
        for w in self.worlds:
            w.write_all_instances_to_gpu()
