"""The cooperative engines as kernels, compiled with NVRTC for a GPU or with the C++ compiler for the CPU.

    k = CoopKernel(model)                                 # model: tds_bake.coop.model.CoopModel
    k = CoopKernel(model, engine="limbs")                 # a trunk with limbs: many times faster (limbs.py; it says if a model does not fit)
    k = CoopKernel(model, engine="limbs", device="cpu")   # the same equations in C++, a thread a core
    k.step(qpos, qvel, ws, ctrl, fric, substeps)          # float32 arrays of shape (rows, worlds), updated in place

step() takes the arrays of any library (arrays.py): PyTorch, Warp or CuPy on a GPU, NumPy, PyTorch or Warp on the CPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys

from . import arrays, codegen, limbs

CACHE = os.path.join(os.path.expanduser(os.environ.get("TDS_BAKE_CACHE", "~/.cache/tds_bake")), "coop")


def _ok(res):
    err, *rest = res if isinstance(res, tuple) else (res,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA error {err}")
    return rest[0] if len(rest) == 1 else rest


def _cached(name, text, options, suffix, build):
    """The path of build(source file, output file), kept by the hash of the text and the options."""
    key = hashlib.sha256("|".join([text, *options]).encode()).hexdigest()[:20]
    path = os.path.join(CACHE, f"{name}-{key}{suffix}")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        source, new = os.path.join(CACHE, f"{name}-{key}{'.cpp' if suffix == '.so' else '.cu'}"), f"{path}.{os.getpid()}"
        with open(source, "w") as f:
            f.write(text)
        build(source, new)
        os.replace(new, path)  # (another process may build the same)
    return path


def compile_cubin(src, arch, fast_math=False, name="coop"):
    """CUBIN bytes of the kernel text, and their file."""
    options = [f"--gpu-architecture=sm_{arch}", "-std=c++17", "-default-device", "-lineinfo"] + ["--use_fast_math"] * bool(fast_math)

    def build(_, output):
        from cuda.bindings import nvrtc

        opts = [x.encode() for x in options]
        prog = _ok(nvrtc.nvrtcCreateProgram(src.encode(), b"coop.cu", 0, [], []))
        err = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
        log = b" " * _ok(nvrtc.nvrtcGetProgramLogSize(prog))
        nvrtc.nvrtcGetProgramLog(prog, log)
        if int(err) != 0:
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        cubin = b" " * _ok(nvrtc.nvrtcGetCUBINSize(prog))
        _ok(nvrtc.nvrtcGetCUBIN(prog, cubin))
        with open(output, "wb") as f:
            f.write(cubin)

    path = _cached(name, src, options, ".cubin", build)
    with open(path, "rb") as f:
        return f.read(), path


def compile_cpu(src, fast_math=False, name="coop"):
    """The file of a shared library with the kernel text's coop_step, for this computer's CPU."""
    cxx = os.environ.get("CXX", "c++")
    # (without the first four, fminf and fmaxf are calls; -ffast-math would also change the float mode of the whole process)
    options = ["-O3", "-march=native", "-std=c++17", "-fno-math-errno", "-fno-trapping-math", "-ffinite-math-only", "-fno-signed-zeros"]
    options += ["-fassociative-math", "-freciprocal-math"] * bool(fast_math) + ["-fopenmp"] * (sys.platform != "darwin")

    def build(source, output):
        if shutil.which(cxx) is None:
            raise RuntimeError(f"the CPU kernels need a C++ compiler, {cxx!r} is not found (set CXX)")
        run = subprocess.run([cxx, *options, "-fPIC", "-shared", source, "-o", output], capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"{cxx} failed:\n{run.stderr}")

    return _cached(name, src, [cxx, *options, platform.node()], ".so", build)  # (-march=native: not for another computer)


class _Gpu:
    """The kernel in a GPU's primary context, which PyTorch, Warp and CuPy use too."""

    def __init__(self, source, device, fast_math, threads, worlds_per_block):
        from cuda.bindings import driver as cu

        self.cu, self.threads, self.wpb = cu, threads, worlds_per_block
        _ok(cu.cuInit(0))
        dev = _ok(cu.cuDeviceGet(device))
        self.context = _ok(cu.cuDevicePrimaryCtxRetain(dev))
        A = cu.CUdevice_attribute
        arch = [_ok(cu.cuDeviceGetAttribute(a, dev)) for a in (A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)]
        cubin, self.path = compile_cubin(source, "%d%d" % tuple(arch), fast_math)
        with self.current():
            self.module = _ok(cu.cuModuleLoadData(cubin))
            self.func = _ok(cu.cuModuleGetFunction(self.module, codegen.KERNEL.encode()))
            A = cu.CUfunction_attribute
            regs, shared, local = (_ok(cu.cuFuncGetAttribute(a, self.func)) for a in (
                A.CU_FUNC_ATTRIBUTE_NUM_REGS, A.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES))
        self.about = f"{worlds_per_block} worlds per block, {regs} registers, {shared} B shared, {local} B local per thread"

    @contextlib.contextmanager
    def current(self):
        """Leaves the caller's context as it was: Warp, for one, has none between its calls."""
        _ok(self.cu.cuCtxPushCurrent(self.context))
        try:
            yield
        finally:
            _ok(self.cu.cuCtxPopCurrent())

    def __call__(self, args, stream):
        params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        blocks = (args[0].value + self.wpb - 1) // self.wpb
        with self.current():
            _ok(self.cu.cuLaunchKernel(self.func, blocks, 1, 1, self.threads, 1, 1, 0, stream or 0, ctypes.addressof(params), 0))


class _Cpu:
    def __init__(self, source, fast_math):
        self.path = compile_cpu(source, fast_math)
        self.func = getattr(ctypes.CDLL(self.path), codegen.KERNEL)
        self.func.restype = None
        self.about = "CPU"

    def __call__(self, args, stream):
        self.func(*args)


class CoopKernel:
    def __init__(self, model, worlds_per_block=2, max_contacts=None, fast_math=False, device=0, engine="general", lanes=None, forces=False):
        """device: the number of a GPU, or "cpu" (which ignores worlds_per_block and lanes). forces: step() can apply forces."""
        self.model, self.gpu, self.forces = model, device != "cpu", forces
        if engine == "limbs":  # (max_contacts does not apply: every candidate may touch)
            lanes = (lanes or len(limbs.layout(model)[0])) if self.gpu else 1
            self.source = limbs.source(model, lanes, forces)
            threads, worlds_per_block = 128, 128 // lanes
        else:
            self.source = codegen.source(model, worlds_per_block, max_contacts, forces)
            threads = 32 * worlds_per_block
        self.run = _Gpu(self.source, device, fast_math, threads, worlds_per_block) if self.gpu else _Cpu(self.source, fast_math)

    def __repr__(self):
        return f"CoopKernel({self.run.about})"

    def step(self, qpos, qvel, ws, ctrl, fric=None, substeps=1, out=None, stats=None, stream=None, force=None):
        """One launch: ``substeps`` steps of every world. float32 arrays with equal distances between their rows: qpos (nq, n),
        qvel and ws (nv, n; ws: the last step's accelerations, or None), ctrl (nu, n); fric (n,): the friction of a world's
        contacts instead of the model's. out = (qpos, qvel, ws) to write elsewhere (default: in place). stats (16, n):
        counters of every world (nw_step in newton_kernel.h). stream: the handle of a CUDA stream (default: the one that
        qpos's library uses now). force (nv, n): forces on the dofs from outside, as MuJoCo's qfrc_applied. On the CPU the call returns when the step is done, on a GPU when it is launched."""
        m, start = self.model, out is None
        if force is not None and not self.forces:
            raise ValueError("force: this kernel was made without forces, use CoopKernel(..., forces=True)")
        address, n, stride = arrays.rows("qpos", qpos, self.gpu, m.nq, written=start)

        def take(name, x, count, written=False, optional=False):
            return None if x is None and optional else arrays.rows(name, x, self.gpu, count, n, None if count == 1 else stride, written)[0]

        inputs = [address, take("qvel", qvel, m.nv, start), take("ws", ws, m.nv, start, optional=True), take("ctrl", ctrl, m.nu)]
        outputs = inputs[:3] if start else [take(f"out[{i}]", x, k, True) for i, (x, k) in enumerate(zip(out, (m.nq, m.nv, m.nv)))]
        ints, pointers = ctypes.c_int, ctypes.c_void_p
        args = (ints(n), ints(stride), *map(pointers, inputs), pointers(take("fric", fric, 1, optional=True)), *map(pointers, outputs),
                ints(substeps), pointers(take("stats", stats, 16, True, optional=True)), pointers(take("force", force, m.nv, optional=True)))
        self.run(args, arrays.stream(qpos) if self.gpu and stream is None else stream)
