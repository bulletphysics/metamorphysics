"""Drawing a world in a pytinyopengl3 window whatever device it is on, and moving it from one to another.

The examples draw by writing the bodies' transforms into the renderer's instance buffer with the world's own kernels:
World.sync_transforms_to_vbo, sync_linked_transforms_to_vbo, sync_robot_visuals_to_vbo, color_solver_cells_to_vbo.
Where they write depends on the device the world is on in that frame, which can change (world.to(device)):

  * a world on the GPU OpenGL renders on (GL_DEVICE), or split across GPUs, writes the buffer in place: OpenGL maps
    it into CUDA (CUDA/OpenGL interop; a split world copies its other GPUs' transforms over itself);
  * a world on the CPU has no interop: its kernels write host arrays laid out as the buffer, and the instances they
    wrote go from there into the renderer and up to OpenGL;
  * a world on another GPU writes arrays on its GPU. draw() copies the instances it wrote across into the mapped
    buffer, peer-to-peer where the GPUs allow it (enable_peer_access), once it knows which they are: its first frame
    goes through the host, as for a CPU world (and as every frame of mapped() off the interop does).

    with viewer_sync.mapped(app, world) as vbo:       # every frame: the instance buffer, or arrays laid out as it
        world.sync_transforms_to_vbo(vbo.positions, vbo.orientations, 0, n)
        world.sync_linked_transforms_to_vbo(vbo.positions, vbo.orientations, n)

    viewer_sync.draw(app, world, num_bodies=n, links=n)  # the same, for the usual calls

Off the interop, mapped() fills the arrays with NaN first and passes on only the instances the block wrote, so
instances the example writes itself (write_single_instance_transform_to_cpu) keep their poses. vbo.colors works the
same way; vbo.vertices (deforming a registered mesh) needs the interop.

Mover moves worlds between devices while an example runs: on a key in the window (M), which cycles them through the
CPU, each GPU and all GPUs (one scene split across them) and shows where they are in the window title, and at the
frames --move-at names, for tests:

    viewer_sync.add_arguments(parser)                  # --move-at 30:cpu,60:cuda
    mover = viewer_sync.Mover(world, args, app=app, title=title)   # app=None headless
    while ...:
        mover.update()                                 # once a frame, before stepping: moves when it is time
        world.step(dt)
        viewer_sync.draw(app, world)

A world that cannot move (given its engine's arrays with no on_move callback to rebuild them: world.cannot_move, see
world_frontend.py) stays where it is, and the key says why. A scene that keeps arrays of its own on the world's
device follows it with world.on_move; Mover(on_move=...) runs after the move for what a viewer keeps.
"""

import atexit
import contextlib
import sys
import time

import numpy as np

#   Fallback CUDA device when no active OpenGL context is queried.
GL_DEVICE = 0
_gl_device_cache = None


def gl_device():
    """CUDA device ordinal backing the current OpenGL context (queries cuda_gl_devices), or GL_DEVICE."""
    global _gl_device_cache
    if _gl_device_cache is not None:
        return _gl_device_cache
    try:
        from example_viewer import tiny_viewer
        p = tiny_viewer()
        if hasattr(p, "cuda_gl_devices"):
            devs = p.cuda_gl_devices()
            if devs:
                _gl_device_cache = int(devs[0])
                return _gl_device_cache
    except Exception:
        pass
    return GL_DEVICE


def _set_cuda_device(dev):
    mmp = sys.modules.get("metamorphysics")
    if mmp is not None and hasattr(mmp, "set_device") and getattr(mmp, "backend", "cuda") != "cpu":
        mmp.set_device(dev)


# ======================================================================================
# Drawing
# ======================================================================================

def backend(world):
    """'cpu' or 'cuda': the engine a world (a World, or a native world) runs on now."""
    kind = getattr(world, "backend", None)
    if kind is None:
        kind = getattr(sys.modules.get(type(world).__module__), "backend", "cuda")
    return kind


def path(world):
    """How a world's transforms reach OpenGL this frame: 'interop' (it writes the mapped buffer), 'host' (a CPU world
    writes host arrays) or 'copy' (a world on another GPU writes arrays there, copied across)."""
    if backend(world) == "cpu":
        return "host"
    devices = getattr(world, "devices", None)
    if devices is not None and len(devices) > 1 or hasattr(world, "worlds"):
        return "interop"    # (a world of several, split or sharded, copies its other GPUs' transforms over itself)
    gl_dev = gl_device()
    device = getattr(world, "device", gl_dev)
    if isinstance(device, int) and device >= 0 and device != gl_dev:
        return "copy"
    return "interop"


class _Arrays:
    """Arrays laid out as the renderer's instance buffer (a float4 position, orientation and colour per instance),
    in host memory or on a GPU, which the world's kernels write instead of the buffer."""

    def __init__(self, num_instances, world=None):
        self.num_instances = n = num_instances
        self.host = np.empty((3, n, 4), np.float32)             # positions, orientations, colours
        self.device = None
        if world is not None:   # another GPU: arrays there, copied across after the kernels
            self.device, self.engine = world.device, world.engine
            self.buffers = [world.engine.DeviceBuffer(max(16, 16 * n), device=self.device) for _ in range(3)]
            self.ptrs = [b.ptr for b in self.buffers]
            self.unwritten = np.full((n, 4), np.nan, np.float32)
            self.spans = {}     # draw()'s arguments -> the (array, first instance, count) runs it writes
            enable = getattr(world.engine, "enable_peer_access", None)
            if enable is not None:
                enable([gl_device(), self.device])    # (where the GPUs cannot, the copies go through the host)
        else:
            self.ptrs = [self.host[i].ctypes.data for i in range(3)]

    def clear(self, which):
        """Marks array `which` unwritten (NaN), so what the kernels write shows."""
        if self.device is None:
            self.host[which].fill(np.nan)
        else:
            self.buffers[which].upload(self.unwritten)

    def write(self, which, first, rows):
        if self.device is None:
            self.host[which][first:first + len(rows)] = rows
        elif len(rows):
            self.engine.upload_device(self.ptrs[which] + 16 * first, rows)

    def written_spans(self, colors):
        """The runs of instances the kernels wrote (not NaN) in the arrays as fetched: (array, first, count); the
        orientations' runs are the positions'."""
        spans = []
        for which in (0, 2) if colors else (0,):
            written = ~np.isnan(self.host[which][:, 3])
            edges = np.flatnonzero(np.diff(np.concatenate([[0], written.astype(np.int8), [0]])))
            for first, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
                spans += [(which, first, end - first)] + ([(1, first, end - first)] if which == 0 else [])
        return spans

    def fetch(self, which):
        if self.device is not None:
            raw = self.buffers[which].download(16 * self.num_instances)
            self.host[which] = np.frombuffer(raw, np.float32).reshape(-1, 4)
        return self.host[which]


class _Vbo:
    """What mapped() yields off the interop: cuda_map_vbo()'s addresses, of the arrays the world writes instead."""

    def __init__(self, arrays, world=None, key=None, spans=None):
        self._arrays = arrays
        self.num_instances = arrays.num_instances
        self.positions, self.orientations = arrays.ptrs[0], arrays.ptrs[1]
        self.colors_written = False
        self.world, self.key, self.spans = world, key, spans    # spans: draw()'s runs, known: copied across

    @property
    def colors(self):
        if not self.colors_written:
            self.colors_written = True
            if self.spans is None:
                self._arrays.clear(2)
        return self._arrays.ptrs[2]

    def write(self, which, first_instance, rows):
        if which == "colors":
            self.colors     # (marks them written)
        self._arrays.write(_ARRAYS.index(which), first_instance, rows)

    @property
    def vertices(self):
        raise RuntimeError("deforming a mesh (vbo.vertices) needs CUDA/OpenGL interop: a world on the GPU OpenGL "
                           "renders on")


_ARRAYS = ("positions", "orientations", "colors")


def write_rows(vbo, which, first_instance, rows):
    """Writes float4 rows - an (n, 4) array: colours (r, g, b, a), positions (x, y, z, 1) or orientations - into the
    vbo's array `which` ('colors', 'positions' or 'orientations') from instance first_instance on: a host-to-device
    copy into the mapped buffer on the interop, into the arrays mapped() writes otherwise."""
    rows = np.ascontiguousarray(rows, np.float32).reshape(-1, 4)
    if isinstance(vbo, _Vbo):
        vbo.write(which, first_instance, rows)
    elif len(rows):
        import metamorphysics
        metamorphysics.upload_device(getattr(vbo, which) + 16 * first_instance, rows)


class _Renderer:
    """An app's instances: which internal slot (the buffer's order, by shape) each instance id has."""

    def __init__(self, app):
        self.app = app
        self.arrays = {}
        self.slot_ids = None

    def ids(self, slots):
        """Instance ids of buffer slots (write_*_to_cpu take ids; the kernels write slots)."""
        renderer = self.app.renderer
        n = renderer.get_total_num_instances()
        if self.slot_ids is None or len(self.slot_ids) != n:
            ids = np.arange(n, dtype=np.int32)
            internal = (np.asarray(renderer.get_internal_instance_indices(ids), np.int64)
                        if hasattr(renderer, "get_internal_instance_indices") else ids)
            self.slot_ids = np.full(n, -1, np.int32)
            ok = (internal >= 0) & (internal < n)
            self.slot_ids[internal[ok]] = ids[ok]
        return self.slot_ids[slots]


_renderers = {}


def _renderer(app):
    entry = _renderers.get(id(app))
    if entry is None or entry.app is not app:
        entry = _renderers[id(app)] = _Renderer(app)
    return entry


def _upload(app, renderer, arrays, vbo):
    """The instances the kernels wrote, from the arrays into the renderer and up to OpenGL."""
    positions = arrays.fetch(0)
    written = np.flatnonzero(~np.isnan(positions[:, 3]))
    if len(written):
        orientations = arrays.fetch(1)
        ids = renderer.ids(written)
        app.renderer.write_instance_transforms_to_cpu(ids, positions[written, :3], orientations[written])
    if vbo.colors_written:
        colors = arrays.fetch(2)
        painted = np.flatnonzero(~np.isnan(colors[:, 3]))
        if len(painted):
            from example_viewer import tiny_viewer
            pytinyopengl3 = tiny_viewer()
            write = app.renderer.write_single_instance_color_to_cpu
            for instance, (r, g, b, a) in zip(renderer.ids(painted).tolist(), colors[painted].tolist()):
                write(pytinyopengl3.TinyVector3f(r, g, b), a, instance)
    app.renderer.write_transforms()


def map_vbo(app, world, key=None):
    """app.cuda_map_vbo() for the device the world is on now: OpenGL's instance buffer mapped into CUDA, for a world
    on the OpenGL GPU or split across GPUs; else arrays laid out as it (see the module's docstring). Pair it with
    unmap_vbo(app, vbo), or use mapped(). key (draw()'s): the same instances are written every frame under it, so
    from its second frame a world on another GPU has them copied across, not through the host."""
    how = path(world)
    if how == "interop":
        _set_cuda_device(gl_device())
        return app.cuda_map_vbo(False)
    draw_key = key
    renderer = _renderer(app)
    n = app.renderer.get_total_num_instances()
    key = (how, getattr(world, "device", None) if how == "copy" else None, n)
    arrays = renderer.arrays.get(key)
    if arrays is None:
        renderer.arrays.clear()     # (one set at a time: a world moved elsewhere frees the old one)
        arrays = renderer.arrays[key] = _Arrays(n, world if how == "copy" else None)
    spans = arrays.spans.get(draw_key) if how == "copy" and draw_key is not None else None
    if spans is None:
        arrays.clear(0)
    return _Vbo(arrays, world, draw_key, spans)


def unmap_vbo(app, vbo):
    """app.cuda_unmap_vbo(), or off the interop: the instances written into the arrays go to the renderer - copied
    across into the instance buffer when the vbo's draw() knows them, else through the host."""
    if not isinstance(vbo, _Vbo):
        _set_cuda_device(gl_device())
        app.cuda_unmap_vbo()
    elif vbo.spans is not None:
        _copy_across(app, vbo)
    else:
        arrays = vbo._arrays
        _upload(app, _renderer(app), arrays, vbo)
        if vbo.key is not None and arrays.device is not None:
            arrays.spans[vbo.key] = arrays.written_spans(vbo.colors_written)


def _copy_across(app, vbo):
    """The runs a world on another GPU wrote, from its arrays into OpenGL's instance buffer (mapped into CUDA on
    gl_device()), device to device: peer-to-peer where enabled."""
    arrays = vbo._arrays
    vbo.world.synchronize()     # (its kernels ran on its own stream)
    _set_cuda_device(gl_device())
    gl = app.cuda_map_vbo(False)
    try:
        targets = (gl.positions, gl.orientations, gl.colors)
        for which, first, count in vbo.spans:
            arrays.engine.copy_device(targets[which] + 16 * first, arrays.ptrs[which] + 16 * first, 16 * count)
    finally:
        app.cuda_unmap_vbo()


@contextlib.contextmanager
def mapped(app, world, key=None):
    """map_vbo() and unmap_vbo() around a block: the instance buffer for the world's kernels to write this frame."""
    vbo = map_vbo(app, world, key)
    try:
        yield vbo
    except BaseException:
        if not isinstance(vbo, _Vbo):
            app.cuda_unmap_vbo()
        raise
    unmap_vbo(app, vbo)


def draw(app, world, first_instance=0, num_bodies=-1, links=None, robot_visuals=None, colors=None):
    """Draws a world's bodies on whatever device it is on now: body i on instance first_instance + i (num_bodies of
    them, all by default, none with 0); with links (an instance), the set_render_links instances from there on; with
    robot_visuals (an instance), the set_robot_visuals instances at that base; with colors ('cell' or 'batch'), the
    bodies coloured by solver cell."""
    key = (first_instance, num_bodies, links, robot_visuals, colors, getattr(world, "num_bodies", None))
    with mapped(app, world, key) as vbo:
        if num_bodies != 0:
            #   (only the arguments given: a multigpu.ShardedWorld takes no count)
            extra = (first_instance, num_bodies) if num_bodies > 0 else (first_instance,) if first_instance else ()
            world.sync_transforms_to_vbo(vbo.positions, vbo.orientations, *extra)
        if links is not None:
            world.sync_linked_transforms_to_vbo(vbo.positions, vbo.orientations, links)
        if robot_visuals is not None:
            world.sync_robot_visuals_to_vbo(vbo.positions, vbo.orientations, robot_visuals)
        if colors:
            world.color_solver_cells_to_vbo(vbo.colors, colors, first_instance)


# ======================================================================================
# Moving
# ======================================================================================

def parse_moves(text):
    """'30:cpu,60:cuda' -> [(30, 'cpu'), (60, 'cuda')]. A device is World.to's: cpu, cuda, cuda:N, N, or several
    GPUs - 0+1, both, all (0,1 also works: a part without a colon continues the device before it)."""
    moves = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part or not part.split(":", 1)[0].strip().isdigit():
            if not moves or ":" in part:
                raise ValueError(f"--move-at: {part!r} is not STEP:DEVICE")
            moves[-1] = (moves[-1][0], moves[-1][1] + "," + part)
            continue
        step, device = part.split(":", 1)
        if not device.strip():
            raise ValueError(f"--move-at: {part!r} names no device")
        moves.append((int(step), device.strip()))
    return sorted(moves, key=lambda move: move[0])


def _move_list(text):
    import argparse
    try:
        return parse_moves(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def add_arguments(parser):
    """--move-at, for Mover."""
    parser.add_argument("--move-at", type=_move_list, default=[], metavar="STEP:DEVICE,...",
                        help="move the world to another device at these frames (counted from 0, before stepping): "
                             "30:cpu,60:cuda,90:1,120:0+1 - cpu, cuda, a GPU's number, or several GPUs (0+1, both, "
                             "all: the scene split across them). In a window, M cycles the world through the CPU, each "
                             "GPU and all GPUs")


def device_argument(device):
    """A --move-at or cycle device as World.to takes it."""
    if isinstance(device, str):
        d = device.strip().lower()
        if d == "both":
            return [0, 1]
        if "+" in d:
            return [int(t) for t in d.split("+") if t.strip()]
        if d.isdigit():
            return int(d)
    return device


def label(world):
    """Where a world is: 'CPU', 'GPU 1', 'GPUs 0+1'."""
    if backend(world) == "cpu":
        return "CPU"
    devices = getattr(world, "devices", None) or [getattr(world, "device", 0)]
    if len(devices) > 1:
        return "GPUs " + "+".join(str(d) for d in devices)
    return f"GPU {devices[0]}"


def _cuda_device_count():
    try:
        import metamorphysics
    except ImportError:
        return 0
    if getattr(metamorphysics, "backend", "cuda") != "cuda":
        return 0
    try:
        return int(metamorphysics.device_count())
    except Exception:  # noqa: BLE001 - no driver: no GPUs to move to
        return 0


def cycle_devices():
    """The devices the key cycles through: the CPU, each GPU, all GPUs (with more than one)."""
    count = _cuda_device_count()
    devices = ["cpu"] + list(range(count))
    if count > 1:
        devices.append(list(range(count)))
    return devices


def cannot_move(world):
    """None, or why the world cannot move, where that is known before trying (World.cannot_move); World.to says
    why otherwise."""
    if not callable(getattr(world, "to", None)):
        return f"it is a {type(world).__name__}, not a World"
    try:
        reason = getattr(world, "cannot_move", None)
    except Exception:  # noqa: BLE001
        reason = None
    return reason if isinstance(reason, str) and reason else None


def cannot_split(world):
    """None, or why the world cannot be split across GPUs although it can move: a scene that drives the collision
    stages or gives the world arrays of its engine (and rebuilds them with world.on_move) runs on one world, and a
    split world has none of those calls."""
    bound = getattr(world, "_bound", None)     # (World's record of those calls)
    if bound:
        return ("a scene split across GPUs has none of the calls it drives one world with (" +
                ", ".join(sorted(set(bound))) + ")")
    return None


class Mover:
    """Moves worlds (one, or a list moved together) between devices: at the frames --move-at names, and on a key in
    the window, which cycles them through cycle_devices() and shows where they are in the title.

    worlds: a World or a list of them. args: the parsed arguments (--move-at). app: the window (None headless).
    title: the window title, to which the device is added. on_move(mover): runs after every move, for what an
    example keeps of the device (it can read mover.worlds). Make the Mover after the example's own key handlers
    that do not pass keys on (viewer_controls.FlyCamera), and before TinyImGui (which passes on the keys its panel
    does not take)."""

    KEYS = (ord("m"), ord("M"))

    def __init__(self, worlds, args=None, app=None, title=None, moves=None, on_move=None, log=None, keys=KEYS):
        self.worlds = list(worlds) if isinstance(worlds, (list, tuple)) else [worlds]
        self.moves = list(moves if moves is not None else getattr(args, "move_at", None) or [])
        self.app, self.title, self.on_move = app, title, on_move
        self.log = log or (lambda text: print(text, flush=True))
        self.frame = 0
        self.requested = False
        self.note = ""
        self.keys = tuple(keys)
        self._key_down = False
        self.moved = 0
        self.refused = set()        # names of the devices a move to was refused
        if app is not None:
            window = app.window
            self._previous_key = window.get_keyboard_callback() if hasattr(window, "get_keyboard_callback") else None
            window.set_keyboard_callback(self._on_key)
            #   pytinyopengl3 keeps the callback in a static std::function, destroyed after Python is finalized: a
            #   Python callable left there crashes the exit (see picking.exit_now). Give back the one it had.
            atexit.register(self._release)
            self.show()
            self.log("keys: M moves the world to the next device (" +
                     " -> ".join(self._name(d) for d in cycle_devices()) + ")")

    # --- the window ---------------------------------------------------------

    def _release(self):
        try:
            self.app.window.set_keyboard_callback(self._previous_key)
        except Exception:  # noqa: BLE001 - (no callback to give back: nothing more to do)
            pass

    def _on_key(self, key, state):
        if key in self.keys:
            if state and not self._key_down:
                self.requested = True
            self._key_down = bool(state)
            return
        if self._previous_key:
            self._previous_key(key, state)
        elif key == 27 and state:
            self.app.window.set_request_exit()

    def show(self):
        """The world's device in the window title."""
        if self.app is None or not hasattr(self.app.window, "set_window_title"):
            return
        where = label(self.worlds[0]) if self.worlds else "?"
        text = f"{self.title or 'Metamorphysics'} - {where}"
        if self.note:
            text += f" ({self.note})"
        self.app.window.set_window_title(text)

    # --- moving -------------------------------------------------------------

    @staticmethod
    def _name(device):
        if isinstance(device, (list, tuple)):
            return "GPUs " + "+".join(str(d) for d in device)
        if isinstance(device, int):
            return f"GPU {device}"
        return {"cpu": "CPU", "cuda": "GPU"}.get(str(device).lower(), str(device))

    def next_device(self):
        """The device after the worlds' current one in cycle_devices(), leaving out those a move to was refused
        (or which would be: a split of a world that cannot split)."""
        devices = cycle_devices()
        world = self.worlds[0]
        skip = [d for d in devices if self._name(d) in self.refused or
                isinstance(d, list) and any(cannot_split(w) for w in self.worlds)]
        here = "cpu" if backend(world) == "cpu" else list(getattr(world, "devices", [getattr(world, "device", 0)]))
        if isinstance(here, list) and len(here) == 1:
            here = here[0]
        index = next((i for i, d in enumerate(devices) if d == here), -1)
        for k in range(1, len(devices) + 1):
            device = devices[(index + k) % len(devices)]
            if device not in skip or device == here:
                return device
        return here

    def update(self, stepping=True):
        """Once a frame, before stepping: moves the worlds when --move-at names this frame or the key was pressed.
        stepping=False for a frame that does not step (paused): it does not count, but the key still moves. Returns
        whether they moved."""
        moved = False
        while stepping and self.moves and self.moves[0][0] <= self.frame:
            step, device = self.moves.pop(0)
            moved |= self.move(device_argument(device), why=f"frame {self.frame}")
        if self.requested:
            self.requested = False
            moved |= self.move(self.next_device(), why="key")
        if stepping:
            self.frame += 1
        return moved

    def attach(self):
        """Counts the first world's steps instead of frames: update() runs before each of its steps, for code that
        steps the world in many places (an example's --check). Returns the mover."""
        world = self.worlds[0]
        native_step = getattr(type(world), "__getattr__", None)
        if not self.moves and self.app is None or native_step is None or not callable(getattr(world, "to", None)):
            return self     # (nothing to do: the step stays the world's own)

        def step(*a, **k):
            self.update()
            return native_step(world, "step")(*a, **k)   # (the step of the native world it is on now)
        world.__dict__["step"] = step
        return self

    def move(self, device, why=""):
        """Moves every world to device; on failure, puts back the ones already moved and says why. Returns whether
        they moved."""
        name = self._name(device)
        several = isinstance(device, (list, tuple)) and len(device) > 1 or \
            isinstance(device, str) and ("," in device or device.strip().lower() in ("all", "cuda:all"))
        for world in self.worlds:
            reason = cannot_move(world) or (cannot_split(world) if several else None)
            if reason:
                return self._refuse(name, reason, why)
        start = time.perf_counter()
        done = []
        try:
            for world in self.worlds:
                home = self._home(world)
                world.to(device)
                done.append((world, home))
        except Exception as e:  # noqa: BLE001 - reported, the example goes on where it was
            for world, home in reversed(done):
                try:
                    world.to(home)
                except Exception:  # noqa: BLE001
                    pass
            return self._refuse(name, f"{type(e).__name__}: {e}", why)
        ms = 1000 * (time.perf_counter() - start)
        world = self.worlds[0]
        if all(self._home(w) == home for w, home in done):
            self.log(f"move: {why + ': ' if why else ''}{name}: already on {label(world)}")
            return False
        self.moved += 1
        self.note = ""
        self.log(f"move: {why + ': ' if why else ''}moved to {label(world)} ({world.device_name}) in {ms:.0f} ms"
                 + (f", {len(self.worlds)} worlds" if len(self.worlds) > 1 else ""))
        self.show()
        if self.on_move is not None:
            self.on_move(self)
        return True

    def _refuse(self, name, reason, why):
        self.refused.add(name)      # (the key passes it by from now on)
        self.log(f"move: {why + ': ' if why else ''}cannot move to {name}: {reason}")
        self.note = f"cannot move: {reason}"
        if len(self.note) > 120:
            self.note = self.note[:117] + "..."
        self.show()
        return False

    @staticmethod
    def _home(world):
        if backend(world) == "cpu":
            return "cpu"
        devices = list(getattr(world, "devices", [world.device]))
        return devices if len(devices) > 1 else devices[0]
