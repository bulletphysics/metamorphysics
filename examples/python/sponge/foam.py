"""Tetrahedral foam models, CUDA graph replay, and NeDO weight loading for sponge_rub."""

import ctypes as ct
import hashlib
import io
import itertools
import os
import shutil
import subprocess
import weakref
import zipfile
from pathlib import Path
from types import SimpleNamespace

import metamorphysics as mmp
import numpy as np

# Order matches SpongeMethod in cuda/Sponge.h.
METHODS = ("neohookean", "corotated", "reduced", "nedo", "nedo_xpbd")
MODEL_NAMES = [
    "Neo-Hookean FEM",
    "Corotated FEM",
    "Reduced deformable",
    "NeDO",
    "NeDO + XPBD volume",
]
SHAPE = (7, 5, 3)
N = 105
P = ct.c_void_p

# 2026-12-05.pt has 24 contiguous little-endian FP32 storages in state_dict order.
# Only this exact layout is supported. Never execute the pickle in a .pt file.
CHECKPOINT_HASH = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"


def add_model_options(parser, *, allow_all=False):
    parser.add_argument(
        "--nedo-backend",
        choices=("triton", "cuda"),
        default="triton",
        help="Fused FP16 Triton kernels or the FP32 cuBLAS reference",
    )
    parser.add_argument("--nedo-dir", type=Path, default=Path.home() / "dev/nedo")
    parser.add_argument(
        "--nedo-checkpoint", type=Path, help="Override the checkpoint in --nedo-dir"
    )
    parser.add_argument(
        "--friction-anchors", action="store_true", help="Use Bullet 4 friction anchors in PGS"
    )
    parser.add_argument(
        "--fem",
        dest="method",
        choices=(*METHODS, "all") if allow_all else METHODS,
        default="neohookean",
        help="Sponge deformation model (default: neohookean). Contacts always use PGS soft-step.",
    )


def read_weights(path):
    if not path.is_file():
        raise SystemExit(f"Missing NeDO checkpoint {path}. Set --nedo-dir or --nedo-checkpoint.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_HASH:
        raise SystemExit("Unsupported NeDO checkpoint. Use the released checkpoints/2026-12-05.pt.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return b"".join(archive.read(f"archive/data/{i}") for i in range(24))


def cuda_target(device):
    driver = ct.CDLL("libcuda.so.1")
    major, minor = ct.c_int(), ct.c_int()
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR. World initialized CUDA already.
    for attribute, value in ((75, major), (76, minor)):
        if driver.cuDeviceGetAttribute(ct.byref(value), attribute, device):
            raise RuntimeError(f"Cannot query CUDA device {device}")
    arch = f"sm_{major.value}{minor.value}"
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mmp_nedo"
    cache.mkdir(parents=True, exist_ok=True)
    return arch, cache


def network_weights(args):
    checkpoint = args.nedo_checkpoint or args.nedo_dir / "checkpoints/2026-12-05.pt"
    return read_weights(checkpoint.expanduser())


def library(path):
    """Allow an explicit shared library or build the standalone target incrementally."""
    if path:
        return path.expanduser().resolve(strict=True)
    name = "mmp_sponge.dll" if os.name == "nt" else "libmmp_sponge.so"
    installed = Path(__file__).with_name(name)
    if installed.is_file():
        return installed
    src = Path(__file__).resolve().parent / "cuda"
    if not (src / "CMakeLists.txt").is_file():
        raise SystemExit("sponge_rub needs the sponge CUDA sources, or --lib PATH.")
    key = hashlib.sha256(str(src).encode()).hexdigest()[:12]
    build = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mmp_sponge" / key
    if not (build / "CMakeCache.txt").exists():
        cmd = ["cmake", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"]
        if shutil.which("ninja"):
            cmd += ["-G", "Ninja"]
        subprocess.run(cmd, check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "mmp_sponge"], check=True)
    return build / name


def mesh(young=80000.0, nu=0.3, rho=110.0):
    """A structured block. Each brick shares the same diagonal across its six tets."""
    grid = np.indices(SHAPE).reshape(3, -1).T
    rest = (grid - [3, 2, 1]) * [0.065 / 6, 0.01, 0.01]
    t = []
    for corner in np.ndindex(6, 4, 2):
        for axes in itertools.permutations(np.eye(3, dtype=int)):
            vertices = corner + np.cumsum(np.vstack(([0, 0, 0], axes)), axis=0)
            t.append(np.ravel_multi_index(vertices.T, SHAPE))
    t = np.asarray(t, np.int32)
    neg = np.linalg.det(rest[t[:, 1:]] - rest[t[:, :1]]) < 0
    t[neg] = t[neg][:, [0, 2, 1, 3]]
    dm = (rest[t[:, 1:]] - rest[t[:, :1]]).transpose(0, 2, 1)
    vol = np.linalg.det(dm) / 6
    b = np.linalg.inv(dm)
    adj = np.zeros((N, 16), np.int32)
    for j in range(N):
        ids = np.unique(t[(t == j).any(axis=1)])
        adj[j, 0] = len(ids) - 1
        adj[j, 1 : len(ids)] = ids[ids != j]
    # Uniform masses, isotropic linear tangent and free rigid motion.
    mass = rho * vol.sum() / N
    mu = young / (2 * (1 + nu))
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    grad = np.concatenate((-b.sum(axis=1, keepdims=True), b), axis=1)
    stiffness = np.zeros((3 * N, 3 * N))
    for j in range(4):
        for k in range(4):
            u, v = grad[:, j], grad[:, k]
            uv = u[:, :, None] * v[:, None, :]
            blocks = lam * uv + mu * (
                uv.transpose(0, 2, 1) + (u * v).sum(axis=1)[:, None, None] * np.eye(3)
            )
            np.add.at(
                stiffness.reshape(N, 3, N, 3).transpose(0, 2, 1, 3),
                (t[:, j], t[:, k]),
                blocks * vol[:, None, None],
            )
    vals, basis = np.linalg.eigh(stiffness / mass)
    if vals[6] <= 0 or np.max(abs(vals[:6])) > 1e-5:
        raise RuntimeError("Expected six rigid modes")
    raw = [t, np.c_[b.reshape(-1, 9), vol], adj, rest, basis[:, 6:30].T, vals[6:30]]
    arrays = [
        np.ascontiguousarray(a, dtype=np.int32 if i in (0, 2) else np.float32)
        for i, a in enumerate(raw)
    ]
    return arrays, (mass, mu, lam, vals[-1])


def pack_model(arrays, props):
    """Native SpongeMesh layout, checked on the C++ side."""
    return b"".join(a.tobytes() for a in arrays) + np.asarray(props, np.float32).tobytes()


class FrameGraph:
    """Replay the entire physics frame. Keep PGS's two warm-start buffers in phase."""

    def __init__(self):
        self.driver = ct.CDLL("libcuda.so.1")
        self.key = None
        self.graphs = []
        self.phase = 0

    def _check(self, code):
        if code:
            message = ct.c_char_p()
            self.driver.cuGetErrorString(code, ct.byref(message))
            raise RuntimeError(f"Sponge frame capture failed: {message.value!r}")

    def _capture(self, pipeline, dt, substeps, stream):
        graph, executable = ct.c_void_p(), ct.c_void_p()
        # Relaxed capture permits allocations on unrelated streams during setup.
        self._check(self.driver.cuStreamBeginCapture_v2(stream, 2))
        try:
            for _ in range(substeps):
                pipeline.step(dt)
        except BaseException:
            self.driver.cuStreamEndCapture(stream, ct.byref(graph))
            if graph:
                self.driver.cuGraphDestroy(graph)
            raise
        self._check(self.driver.cuStreamEndCapture(stream, ct.byref(graph)))
        try:
            self._check(
                self.driver.cuGraphInstantiateWithFlags(ct.byref(executable), graph, ct.c_ulonglong(0))
            )
        finally:
            self.driver.cuGraphDestroy(graph)
        self.graphs.append(
            (executable, weakref.finalize(self, self.driver.cuGraphExecDestroy, executable))
        )

    def run(self, pipeline, dt, substeps):
        world = pipeline.world
        key = (world.bodies_ptr, world.stream_ptr, world.num_constraints, dt, substeps)
        if self.key != key:
            for _, release in self.graphs:
                release()
            self.graphs.clear()
            self.phase = 0
            self.key = key
            self.warmup = 0
        if self.warmup < 2:
            for _ in range(substeps):
                pipeline.step(dt)
            self.warmup += substeps
            return
        stream = ct.c_void_p(world.stream_ptr)
        if self.phase == len(self.graphs):
            self._capture(pipeline, dt, substeps, stream)
        self._check(self.driver.cuGraphLaunch(self.graphs[self.phase][0], stream))
        self.phase ^= substeps & 1


class Foam:
    def __init__(
        self, lib, world, first, count, method, material, iterations, weights, options=None
    ):
        self.world = world
        self.candidates = None
        self.method = METHODS.index(method)
        arrays, props = material
        model = pack_model(arrays, props)
        layout = (
            world.engine.struct_layout.get("b4_RigidBodyData")
            or world.engine.struct_layout["MMP_RigidBodyData"]
        )
        if layout != dict(
            size=80, pos=0, quat=16, linVel=32, angVel=48, collidableIdx=64, invMass=68
        ):
            raise RuntimeError("Unexpected Bullet 4 body layout")
        self.iterations = iterations
        self.lib = api = ct.CDLL(str(lib))
        if not hasattr(api, "foamCreate"):
            raise SystemExit("Rebuild the sponge library or omit --lib for an automatic build")
        self.fused = None
        if weights and options and options.nedo_backend == "triton":
            from .nedo_fused import make_fused

            arch, cache = cuda_target(world.device)
            ids = np.arange(first, first + count * N, dtype=np.int32)
            adjacency = [[i, *row[1 : 1 + row[0]]] for i, row in enumerate(arrays[2])]
            self.fused = make_fused(
                world,
                options.nedo_dir,
                SimpleNamespace(arch=arch, cache=cache),
                N,
                1,
                ids,
                weights,
                adjacency=adjacency,
                block=getattr(options, "block", None) or (128 if count >= 128 else 32),
            )
        api.foamCreate.argtypes = [
            ct.POINTER(P),
            P,
            P,
            ct.c_int,
            ct.c_int,
            P,
            ct.c_size_t,
            P,
            ct.c_size_t,
            P,
        ]
        api.foamStep.argtypes = [P, ct.c_int, ct.c_int, ct.c_float, P]
        api.foamCreate.restype = api.foamStep.restype = ct.c_char_p
        api.foamFree.argtypes = [P]
        api.foamFree.restype = None
        self.h = P()
        error = api.foamCreate(
            ct.byref(self.h),
            world.stream_ptr,
            world.bodies_ptr,
            first,
            count,
            model,
            len(model),
            weights or None,
            len(weights),
            ct.byref(self.fused) if self.fused else None,
        )
        if error:
            self.close()
            raise RuntimeError(error.decode())

    def step(self, dt):
        error = self.lib.foamStep(self.h, self.method, self.iterations, dt, None)
        if error:
            raise RuntimeError(error.decode())
        if self.candidates is None:
            self.world.step(dt)
            return
        w = self.world
        w.compute_aabbs()
        slots = w.compute_contacts_device(self.candidates.ptr, self.num_pairs, self.npairs.ptr)
        w.solve_and_integrate(slots, dt=dt, contact_count_ptr=w.contact_count_ptr)

    def close(self):
        if self.h:
            self.lib.foamFree(self.h)
            self.h = None
