"""World: a physics world on the CPU or a CUDA device, chosen per world, and movable from one to the other.

    import metamorphysics as mmp
    gpu = mmp.World(1000, 64, 0, 0)                  # the CUDA device (the CPU when there is none)
    cpu = mmp.World(1000, 64, 0, 0, device="cpu")    # beside it, in the same process
    gpu.to("cpu")                                    # moved, as it is, to the CPU; .to("cuda") moves it back
    big = mmp.World(100000, device=[0, 1])           # one scene split across two GPUs ("cuda:0,1", "all")

This file is part of both engine modules - metamorphysics (CUDA) and metamorphysics_cpu (the CPU backend, built
next to it) - and runs in the module's namespace when it is imported (metamorphysics_module.cpp). The engines are the
same C++ sources built twice, so each has its own NativeWorld; World holds the native world of the engine its device
asks for, importing the other engine's module the first time a world needs it, and passes everything else on to it.

device: "cpu", "cuda", "cuda:N" or N (CUDA device N), -1 (the current CUDA device), None (the module's own engine:
CUDA if there is a device, else the CPU); or several CUDA devices - [0, 1], "cuda:0,1", "0,1", "all" - for one scene
split across them in space (SplitWorld, world_split.py: a slab per GPU, the bodies near a cut exchanged after every
step). A split world's options are World's keyword arguments too: peer_to_peer, halo, report (see SplitWorld).

World.to(device) moves a world to another device: a new world is built by the calls that built this one - which
World keeps, those that change it rather than ask or step it - and gets the state of the old one:
  * every body's state (positions, orientations, velocities);
  * the robots' (add_robot_model, add_robot_group): each group's arrays (q, qd, control, ..., get_robot_array) and the
    robots' clock (robot_time);
  * the warm starts (NativeWorld.get_warm_starts / set_warm_starts): the contact solver's manifold cache, the soft
    joints' accumulated impulses, the joints as the device has them (broken, motor targets). A moved world so
    continues as the one that did not move: bit-identically between two GPUs of a kind, and as close as the two
    engines' arithmetic allows between the CPU and a GPU. A move into or out of a split world, which has none,
    starts them anew.
Then the world's on_move callbacks run: world.on_move(callback) calls callback(world, old_native) after every move,
with the old native world still open, for a script to make its own arrays of the world's engine anew (DeviceBuffer,
SdfCollider, the pointers of the stage calls, render interop). A world that was given arrays of its engine (the stage
calls with device pointers, clear_body_contacts, articulations with external arrays) or handed out a robot array's
(robot_array_ptr) moves only once it has an on_move callback, which gives the moved world its own; world.cannot_move
says why a world cannot move (None if it can). The pointers a world's properties give (bodies_ptr, stream_ptr, ...)
are its engine's: take them anew after a move. World(..., movable=False) keeps no calls (no copies of their arrays),
and cannot move.
"""

import importlib as _importlib
import sys as _sys

# The native module doubles as a package. Resolve the private directory lazily
# because CPython can set __file__ after the extension's initialization.
class _BindingsPath:
    def __iter__(self):
        import os
        yield os.path.join(os.path.dirname(__file__), "_mmp_modules")


__path__ = _BindingsPath()


def describe(include_layouts=True):
    """Return a structured dictionary of Bullet 4 / Metamorphysics runtime capabilities."""
    return _importlib.import_module("metamorphysics.cli").describe(include_layouts=include_layouts)


def __getattr__(name):
    if name in ("cli", "robots", "tds_coupling", "aruco"):
        # Both engines share the same Python classes, including the CPU-only shim.
        return _importlib.import_module("metamorphysics." + name)
    if name in ("pytinyopengl3", "pytinydiffsim", "pytinykernels", "tds_bake", "ppo"):
        try:
            return _importlib.import_module(__name__ + "." + name)
        except ModuleNotFoundError as error:
            if error.name != __name__ + "." + name:
                raise
            if name == "ppo" and __name__ == "metamorphysics_cpu":
                raise ImportError("metamorphysics.ppo requires a CUDA build of Metamorphysics.") from error
            if name == "ppo":
                raise ImportError("Missing bundled ppo. Reconfigure with -DMMP_BUILD_PPO=ON "
                                  "and rebuild Metamorphysics.") from error
            bundled = error
        # No bundled TDS (the release wheels): the pytinydiffsim wheel's modules, a dependency on Linux x86_64.
        # Registered under this package too, so that a later "import metamorphysics.tds_bake" finds the same module.
        try:
            module = _importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                raise
            raise ImportError(f"No {name}: this Metamorphysics bundles no TDS. Install the pytinydiffsim wheel "
                              "(pip install pytinydiffsim), or rebuild a full checkout with -DMMP_BUILD_TDS=ON."
                              ) from bundled
        import sys as _sys
        _sys.modules[__name__ + "." + name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


NativeWorld = NativeWorld  # (the module's native class, bound by the C++ module before this runs)
#   NativeWorld's arguments in order, for the split world, which takes them by name
_NATIVE_ARGUMENTS = ("max_bodies", "max_pairs_per_body", "max_mesh_vertices", "max_mesh_triangles", "device",
                     "broadphase", "max_compound_pairs", "max_shapes", "max_tri_convex_pairs")

_ENGINE_MODULES = {"cuda": "metamorphysics", "cpu": "metamorphysics_cpu"}

# World methods that neither change what the world is nor step it: not kept for a move.
#   Settings of some bodies, the bodies their first argument: kept per set of bodies (World._keep).
_BODY_SETTINGS = frozenset(("set_body_speculative",))

_QUERIES = frozenset("""
    get_speculative_contacts get_body_speculative get_shape_contact_recycling get_shape_dat get_dat take_dat_stats dat_overlaps
    convex_distances get_robot_colouring robot_colour_stats
    dropped_counts articulation_stats robot_group_info get_robot_array get_inertia_model get_solver
    get_dvi describe_solver get_pgs get_joint_solver get_joint_coupling_iterations raycast_batch raycast
    get_use_cuda_graph cuda_graph_stats get_solver_grid_dimensions get_batch_cell_size body_angle_z
    body_point_to_local get_positions get_orientations get_linear_velocities get_angular_velocities get_body_states
    synchronize peak_counts
    count_strays describe describe_peers global_records
""".split())  # (the last line: a split world's own, world_split.py)
# Calls that advance the world, or move it into a state the move carries itself (the bodies', the robots' arrays and
# clock, the warm starts): not kept.
_STEPS = frozenset("""
    step compute_aabbs compute_overlapping_pairs solve_joints solve_batched_contacts integrate sync_articulations
    compute_robot_dynamics robot_response set_body_states solve_robot_ik set_robot_array set_robot_time
    get_warm_starts set_warm_starts
""".split())
# Drawing: device pointers of the renderer's buffers, for the engine the world is on now. Not kept.
_RENDER = frozenset("""
    sync_transforms_to_vbo sync_linked_transforms_to_vbo sync_transforms_indexed sync_robot_visuals_to_vbo
    color_solver_cells_to_vbo
""".split())
# Calls with arrays or callbacks of the engine (device pointers), or that hand them out (robot_array_ptr, whose
# caller keeps it): a world given them moves only with an on_move callback.
_ENGINE_BOUND = frozenset("""
    compute_overlapping_pairs_device compute_contacts compute_contacts_device batch_contacts solve_contacts
    solve_and_integrate compute_convex_distances set_body_states_device raycast_batch_device clear_body_contacts
    clear_robot_contacts add_articulation_type add_articulation set_articulation_arrays set_articulation_origin
    set_articulation_colour set_articulation_callback set_articulation_native_callback robot_array_ptr
""".split())
# The arrays of a robot group a move copies (all but "bodies", the link bodies add_robot_group gave)
_ROBOT_ARRAYS = ("q", "qd", "qdd", "control", "axis", "links", "response", "stops", "push", "mass_scale", "max_speed")
# Module functions whose setting every engine takes, now and when it is loaded later.
_SHARED_SETTINGS = ("set_compound_midphase",)
_settings = {}
# profile_start's arguments while profiling, for an engine loaded meanwhile
_profiling = None


def _this_module():
    return _module()  # (a weak reference the module sets, not sys.modules[__name__]: see metamorphysics_module.cpp)


def _engine(kind):
    """The module of the engine kind ('cuda' or 'cpu'): this one, or the other, imported (it lies beside this one)."""
    if kind == backend:
        return _this_module()
    name = _ENGINE_MODULES[kind]
    module = _sys.modules.get(name)
    if module is None or getattr(module, "backend", None) != kind:
        try:
            module = _importlib.import_module(name)
        except ImportError as e:
            raise RuntimeError(
                f"a {kind} world needs the {kind} engine, {name}, which is not importable here ({e}); it is built "
                f"beside metamorphysics (MMP_BUILD_CPU_ENGINE) and installed with it") from None
    if getattr(module, "backend", None) != kind or not hasattr(module, "NativeWorld"):
        raise RuntimeError(f"{name} ({getattr(module, '__file__', '?')}) is not a {kind} engine with "
                           f"World(device=...): an older build, or not this one's")
    for setting, (a, k) in _settings.items():
        getattr(module, "_native_" + setting)(*a, **k)
    if _profiling is not None and not getattr(module, "_profiling_started", False):
        module._native_profile_start(*_profiling[0], **_profiling[1])
        module._profiling_started = True
    return module


def _loaded_engines():
    """The engine modules imported so far: this one, and the other if a world asked for it."""
    engines = [_this_module()]
    other = _sys.modules.get(_ENGINE_MODULES["cpu" if backend == "cuda" else "cuda"])
    if other is not None and getattr(other, "backend", None) not in (None, backend):
        engines.append(other)
    return engines


def _cuda_devices():
    try:
        return _engine("cuda").device_count()
    except Exception:
        return 0


_DEVICE_HELP = "'cpu', 'cuda', 'cuda:N', N, or several CUDA devices: [0, 1], 'cuda:0,1', 'all'"


def _cuda_index(device):
    """A single CUDA device index of an entry of a device list: N, 'N', 'cuda:N'."""
    if isinstance(device, int) and not isinstance(device, bool):
        return device
    if isinstance(device, str):
        d = device.strip().lower()
        for prefix in ("cuda:", "gpu:"):
            if d.startswith(prefix):
                d = d[len(prefix):]
        if d.isdigit():
            return int(d)
    raise ValueError(f"device {device!r}: use {_DEVICE_HELP}")


def _devices(indices):
    """('cuda', N) for one device, ('split', [sorted devices]) for several."""
    indices = sorted(set(indices))
    if not indices:
        raise ValueError("no CUDA devices given")
    count = _cuda_devices()
    bad = [d for d in indices if not 0 <= d < count]
    if bad and len(indices) > 1:
        raise ValueError(f"no CUDA device {', '.join(map(str, bad))} (this system has {count})")
    return ("cuda", indices[0]) if len(indices) == 1 else ("split", indices)


def _parse_device(device):
    """(kind, index) of a device argument: ('cpu', -1), ('cuda', the CUDA device, -1 for the current one), or
    ('split', [the CUDA devices])."""
    if device is None:
        if backend == "cpu":
            return "cpu", -1
        return ("cuda", -1) if _cuda_devices() > 0 else ("cpu", -1)
    if isinstance(device, bool):
        raise TypeError(f"device must be {_DEVICE_HELP}")
    if isinstance(device, int):
        return "cuda", device
    if isinstance(device, (list, tuple)):
        return _devices([_cuda_index(d) for d in device])
    if isinstance(device, str):
        d = device.strip().lower()
        if d == "cpu":
            return "cpu", -1
        if d in ("cuda", "gpu"):
            return "cuda", -1
        if d in ("all", "cuda:all", "gpu:all"):
            count = _cuda_devices()
            if count == 0:
                raise ValueError("device 'all': there is no CUDA device")
            return _devices(range(count))
        if "," in d:
            body = d.split(":", 1)[1] if d.startswith(("cuda:", "gpu:")) else d
            return _devices([_cuda_index(t) for t in body.split(",") if t.strip()])
        return "cuda", _cuda_index(d)
    raise TypeError(f"device must be {_DEVICE_HELP}, not {type(device).__name__}")


def _kept(value):
    """value as a call's argument to keep: arrays and lists copied, as the caller may change them afterwards."""
    if isinstance(value, (list, tuple)):
        return type(value)(_kept(v) for v in value)
    if isinstance(value, dict):
        return {k: _kept(v) for k, v in value.items()}
    copy = getattr(value, "copy", None)
    if copy is not None and type(value).__module__ == "numpy":
        return copy()
    return value


def _native(world):
    """The native world of a World (or a native world itself)."""
    return world._native if isinstance(world, World) else world


class _WorldClass(type):
    """World's class: what it lacks, NativeWorld has (hasattr(World, "set_solver"), help(World.step)). Its methods
    taken from the class - World.finalize - call the world's own (through World.__getattr__, so a script that wraps
    one, World.finalize = wrapper, and calls the original from the wrapper, gets the native method)."""

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        native = getattr(NativeWorld, name)
        if not callable(native):
            return native

        def method(self, *a, **k):
            if not isinstance(self, World):
                return native(self, *a, **k)
            return World.__getattr__(self, name)(*a, **k)
        method.__name__, method.__doc__ = name, getattr(native, "__doc__", None)
        return method


class World(metaclass=_WorldClass):
    """A rigid body world on the CPU or a CUDA device: World(*args, device=..., **kwargs), the arguments of
    NativeWorld (max_bodies, max_pairs_per_body, ...) and the device; see the module's world_frontend.py.
    Everything NativeWorld has, World has, on the world's engine. Beside it: backend ('cpu' or 'cuda'),
    device (the CUDA device, or 'cpu'), device_name, engine (the engine's module, for its other classes), native
    (the native world) and to(device)."""

    def __init__(self, *args, device=None, movable=True, peer_to_peer=True, halo=None, report=False, **kwargs):
        if len(args) > 4:  # (NativeWorld's fifth argument is the device)
            if device is not None:
                raise TypeError("World(): device given twice")
            device, args = args[4], args[:4] + (None,) + args[5:]
        kind, index = _parse_device(device)
        self._args = args
        self._kwargs = dict(kwargs)
        self._split_options = dict(peer_to_peer=peer_to_peer, halo=halo, report=report)
        self._movable = movable
        self._calls = []          # (name, args, kwargs, result) of each call kept for a move
        self._last_setting = {}   # (name, key) -> index in _calls of its last setting
        self._structural = 0      # calls kept that are not settings, which a later setting must not pass
        self._bound = []          # calls tying the world to its engine
        self._robot_groups = 0    # add_robot_group calls kept: the groups whose arrays a move copies
        self._move_callbacks = []  # on_move's
        self._kind, self._index = kind, index
        self._native = self._build(kind, index)

    # --- the engine --------------------------------------------------------

    def _build(self, kind, index, moving=False):
        if kind == "split":
            #   (SplitWorld takes NativeWorld's arguments by name, for every GPU's world)
            kwargs = dict(zip(_NATIVE_ARGUMENTS, self._args))
            kwargs.update(self._kwargs)
            kwargs.pop("device", None)
            if moving and kwargs.get("broadphase") in ("dbvh", "robot_dbvh"):
                kwargs["broadphase"] = "robot_lbvh" if kwargs["broadphase"] == "robot_dbvh" else "lbvh"
            return _engine("cuda").SplitWorld(index, **self._split_options, **kwargs)
        args, kwargs = list(self._args), dict(self._kwargs)
        if moving and kind != "cpu":
            if len(args) > 5 and args[5] in ("dbvh", "robot_dbvh"):
                args[5] = "robot_lbvh" if args[5] == "robot_dbvh" else "lbvh"
            elif kwargs.get("broadphase") in ("dbvh", "robot_dbvh"):
                kwargs["broadphase"] = "robot_lbvh" if kwargs["broadphase"] == "robot_dbvh" else "lbvh"
        native_device = index if kind == "cuda" else -1
        if len(args) > 4:
            args[4] = native_device
        else:
            kwargs["device"] = native_device
        return _engine(kind).NativeWorld(*args, **kwargs)

    @property
    def backend(self):
        """'cpu' or 'cuda': the engine the world runs on."""
        return "cpu" if self._kind == "cpu" else "cuda"

    @property
    def device(self):
        """The CUDA device the world is on (a split world's first), or 'cpu'."""
        return "cpu" if self._kind == "cpu" else self._native.device

    @property
    def devices(self):
        """The devices the world runs on: ['cpu'], [its CUDA device], or a split world's CUDA devices."""
        return list(self._index) if self._kind == "split" else [self.device]

    @property
    def device_name(self):
        if self._kind == "split":
            names = sorted({self.engine.device_name(d) for d in self._index})
            return f"{len(self._index)} GPUs ({', '.join(map(str, self._index))}): {', '.join(names)}"
        return self.engine.device_name(0 if self._kind == "cpu" else self._native.device)

    @property
    def engine(self):
        """The module of the world's engine: metamorphysics, or metamorphysics_cpu - for its other classes
        (DeviceBuffer, SdfCollider, ...), which work with this engine's worlds."""
        return _engine(self.backend)

    @property
    def native(self):
        return self._native

    def to(self, device):
        """Moves the world to device ('cpu', 'cuda', 'cuda:N', N, or several CUDA devices), as it is; returns it.
        Its bodies, robots and warm starts go with it (see the module's documentation), then the on_move callbacks
        run."""
        kind, index = _parse_device(device)
        if kind == self._kind and (kind == "cpu" or index == self._index or
                                   (kind == "cuda" and index in (-1, self._native.device))):
            return self
        return self._move(kind, index)

    @property
    def cannot_move(self):
        """None when the world can move to another device (to()), else why not."""
        if not self._movable:
            return "this world was made with movable=False: it kept no calls to build it anew"
        if self._bound and not self._move_callbacks:
            return ("this world cannot move to another engine: it was given arrays of its own engine (" +
                    ", ".join(sorted(set(self._bound))) + "); an on_move callback that gives the moved world its "
                    "own (world.on_move) lets it move")
        return None

    def on_move(self, callback):
        """Calls callback(world, old_native) after every move of the world (to()), once the new native world has
        been built, given the calls and the state of the old one, which is still open (it is closed after the
        callbacks): world.engine, world.device and world.native are the new ones. The place to make the arrays,
        buffers and objects of the world's engine anew (DeviceBuffer, SdfCollider, stage calls' pointers, render
        interop) - and to give the world again what was given to it with the engine's arrays (the calls that are
        not kept: add_articulation, set_articulation_arrays, ...). A world given such arrays can move once it has an
        on_move callback. Returns callback (a decorator, too)."""
        if not callable(callback):
            raise TypeError("on_move takes a callable: callback(world, old_native)")
        self._move_callbacks.append(callback)
        return callback

    def off_move(self, callback):
        """Removes an on_move callback."""
        self._move_callbacks.remove(callback)

    def _move(self, kind, index):
        reason = self.cannot_move
        if reason:
            raise RuntimeError(reason)
        old = self._native
        finalized = any(call[0] == "finalize" for call in self._calls)  # (bodies to carry over)
        states = old.get_body_states() if finalized else None
        robots = None
        if self._robot_groups:
            robots = ([{name: old.get_robot_array(group, name) for name in _ROBOT_ARRAYS}
                       for group in range(self._robot_groups)], getattr(old, "robot_time", None))
        #   The warm starts, between two native worlds: a split world's are its slabs', by their own body indices.
        warm = None
        if finalized and self._kind != "split" and kind != "split":
            warm = old.get_warm_starts()
        native = self._build(kind, index, moving=True)
        try:
            for name, a, k, result in self._calls:
                again = getattr(native, name)(*a, **k)
                if isinstance(result, int) and not isinstance(result, bool) and again != result:
                    raise RuntimeError(f"moving the world: {name} gave {again} on the {kind} engine, {result} before")
            if states is not None and len(states):
                native.set_body_states(states)
            if robots is not None:
                arrays, time = robots
                for group, values in enumerate(arrays):
                    for name, value in values.items():
                        if value.size:
                            native.set_robot_array(group, name, value)
                if time is not None and hasattr(native, "set_robot_time"):
                    native.set_robot_time(time)  # (the warm starts carry the device's clock exactly)
            if warm is not None:
                native.set_warm_starts(warm)
        except BaseException:
            close = getattr(native, "close", None)
            if close is not None:
                close()
            raise
        self._native, self._kind, self._index = native, kind, index
        try:
            for callback in list(self._move_callbacks):
                callback(self, old)
        finally:
            close = getattr(old, "close", None)  # (a split world's threads)
            if close is not None:
                close()
            del old
        return self

    # --- everything else: the native world's ---------------------------------

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        attr = getattr(self._native, name)
        if not callable(attr) or name in _QUERIES or name in _STEPS or name in _RENDER:
            return attr
        if name in _ENGINE_BOUND:
            def bound_call(*a, **k):
                self._bound.append(name)
                return attr(*a, **k)
            return bound_call

        if not self._movable:
            return attr

        def kept_call(*a, **k):
            a, k = _kept(a), _kept(k)  # (the copies kept are the ones the world gets)
            if name == "set_robot_trajectory":  # (start_time None is now, as it is: the replay's now is another)
                if len(a) > 5 and a[5] is None:
                    a = a[:5] + (self._native.robot_time,) + a[6:]
                elif len(a) <= 5 and k.get("start_time") is None:
                    k["start_time"] = self._native.robot_time
            result = attr(*a, **k)
            self._keep(name, a, k, result)
            if name == "add_robot_group":
                self._robot_groups = max(self._robot_groups, int(result) + 1)
            return result
        return kept_call

    def _keep(self, name, a, k, result):
        entry = (name, a, k, result)
        if name.startswith("set_"):
            #   A setting of the same thing (the same first argument) since the last other call replaces it - for a
            #   setting of some bodies (set_body_speculative), of the same bodies.
            first = a[0] if a else k.get("bodies")
            if isinstance(first, (int, str, float)):
                key = (name, first)
            elif name in _BODY_SETTINGS and first is not None:
                key = (name, tuple(int(b) for b in first))
            else:
                key = (name, None)
            at = self._last_setting.get(key)
            if at is not None and at[1] == self._structural:
                self._calls[at[0]] = entry
                return
            self._last_setting[key] = (len(self._calls), self._structural)
        else:
            self._structural += 1
        self._calls.append(entry)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(dir(self._native)))

    def __repr__(self):
        return f"<metamorphysics World on {self.device_name} ({self._native.num_bodies} bodies)>"


# --- module functions -----------------------------------------------------------

def _share(name):
    native = globals()[name]
    globals()["_native_" + name] = native

    def shared(*a, **k):
        result = native(*a, **k)
        _settings[name] = (a, k)
        for engine in _loaded_engines():
            if engine is not _this_module():
                getattr(engine, "_native_" + name)(*a, **k)
        return result
    shared.__name__, shared.__doc__ = name, native.__doc__
    globals()[name] = shared


for _name in _SHARED_SETTINGS:
    if _name in globals():
        _share(_name)

#   The CPU engine's options are the CPU engine module's (metamorphysics_cpu): from either module they go to it,
#   imported for them if no world has needed it yet.
for _name in ("set_cpu_options", "cpu_options"):
    if _name in globals():
        globals()["_native_" + _name] = globals()[_name]


def set_cpu_options(threads=None, spin_us=None, broadphase=None, midphase=None, robots=None):
    """The CPU engine's options, for every CPU world of the process (they share one pool of threads); set them
    between steps. Those not given (None) stay as they are.

    threads: the threads a step runs on, the calling one included (0: the hardware's, the default).
    spin_us: how long an idle thread spins for the next launch before it sleeps (default 200).
    broadphase, midphase, robots: 'serial' (by the calling thread: the fastest for one robot or a small scene),
        'kernels' (on all the threads: for thousands of bodies) or 'auto' (the default: serial for up to 2048 AABBs,
        4096 midphase pairs or 3 robots, or on one thread; the kernels for more). For robots, 'auto' is a robot to a
        thread on all the threads and 'kernels' the GPU's warp kernels.

        mmp.set_cpu_options(threads=1)                      # one robot per process, many processes
        mmp.set_cpu_options(threads=0, broadphase="auto")   # back to the defaults
    """
    _engine("cpu")._native_set_cpu_options(threads=threads, spin_us=spin_us, broadphase=broadphase,
                                           midphase=midphase, robots=robots)


def cpu_options():
    """The CPU engine's options (set_cpu_options): {threads, spin_us, broadphase, midphase, robots}."""
    return _engine("cpu")._native_cpu_options()

_native_device_name = device_name


def device_name(device=0):
    """The name of a CUDA device, or of the CPU engine for 'cpu'."""
    if isinstance(device, str):
        kind, index = _parse_device(device)
        return _engine(kind)._native_device_name(0 if kind == "cpu" else max(index, 0))
    return _native_device_name(device)


#   Classes and functions that live on one device take it as World does ('cpu', 'cuda', 'cuda:1', 1, ...) and run on
#   that device's engine: DeviceBuffer(n, device=world.device) makes a host buffer for a CPU world. They return the
#   engine's own objects (isinstance(buffer, DeviceBuffer) holds for either engine's).
class _RoutedClass(type):
    def __instancecheck__(cls, obj):
        return any(isinstance(obj, getattr(e, "_native_" + cls.__name__)) for e in _loaded_engines())

    def __getattr__(cls, name):
        return getattr(globals()["_native_" + cls.__name__], name)


def _routed(name, position, is_class, submodule=None):
    """Route a module-level class or function with a `device` argument (keyword, or at `position`) by its device
    (submodule: a function of this module's submodule of that name)."""
    holder = globals()[submodule] if submodule else None
    native = getattr(holder, name) if submodule else globals()[name]
    if submodule:
        setattr(holder, "_native_" + name, native)
    else:
        globals()["_native_" + name] = native

    def call(*a, **k):
        a = list(a)
        device = k.get("device", a[position] if len(a) > position else None)
        kind, index = _parse_device(device)
        if kind == "split":
            raise ValueError(f"{name}: one device, not {device!r}")
        native_device = index if kind == "cuda" else -1
        if "device" in k or len(a) <= position:
            k["device"] = native_device
        else:
            a[position] = native_device
        engine = _engine(kind)
        return getattr(getattr(engine, submodule) if submodule else engine, "_native_" + name)(*a, **k)

    if is_class:
        globals()[name] = _RoutedClass(name, (), {"__new__": lambda cls, *a, **k: call(*a, **k),
                                                   "__doc__": native.__doc__, "__module__": native.__module__})
    else:
        call.__name__, call.__doc__ = name, native.__doc__
        if submodule:
            setattr(holder, name, call)
        else:
            globals()[name] = call


for _name, _position, _is_class in (("DeviceBuffer", 1, True), ("ConvexDistance", 0, True), ("SdfCollider", 2, True),
                                    ("MeshQuery", 2, True), ("device_memory", 0, False)):
    if _name in globals():
        _routed(_name, _position, _is_class)
#   (the Piper example's stages: device last)
for _name, _position in (("motors", 7), ("filter", 4), ("transforms", 6)):
    if "piper" in globals() and hasattr(piper, _name):
        _routed(_name, _position, False, submodule="piper")


#   Profiling: every engine in use collects its own zones; the calls go to all of them.
for _name in ("profile_start", "profile_stop", "profile_reset", "profile_enter", "profile_leave",
              "profile_count_step", "profile_report", "profile_zones"):
    if _name in globals():
        globals()["_native_" + _name] = globals()[_name]


def profile_start(*a, **k):
    global _profiling
    _profiling = (a, k)
    for engine in _loaded_engines():
        engine._native_profile_start(*a, **k)
        engine._profiling_started = True


def profile_stop(*a, **k):
    global _profiling
    _profiling = None
    for engine in _loaded_engines():
        engine._native_profile_stop(*a, **k)
        engine._profiling_started = False


def _profile_all(name):
    def call(*a, **k):
        result = None
        for engine in _loaded_engines():
            r = getattr(engine, "_native_" + name)(*a, **k)
            if engine is _this_module():
                result = r
        return result
    call.__name__ = name
    return call


for _name in ("profile_reset", "profile_enter", "profile_leave", "profile_count_step"):
    if "_native_" + _name in globals():
        globals()[_name] = _profile_all(_name)


def _engines_with_zones():
    used = [e for e in _loaded_engines() if e._native_profile_zones()]
    return used or [_this_module()]


def profile_report(*a, **k):
    """profile_report of each engine that timed something (both, with worlds on the CPU and on a GPU)."""
    for engine in _engines_with_zones():
        engine._native_profile_report(*a, **k)


def profile_zones(*a, **k):
    """{zone: {self_seconds, total_seconds, calls}} of every engine that timed something (a zone in both: summed)."""
    zones = {}
    for engine in _engines_with_zones():
        for name, stats in engine._native_profile_zones(*a, **k).items():
            if name in zones:
                zones[name] = {key: zones[name][key] + value for key, value in stats.items()}
            else:
                zones[name] = dict(stats)
    return zones


del _name
