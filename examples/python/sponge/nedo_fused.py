"""Ahead-of-time compilation and packing for NeDO's released FP16 cloth optimizer.

The four Triton kernels come from the local Apache-2.0 NeDO release. Specialize
them for one sheet and offset the per-sheet arrays by CUDA grid dimension Y.
Only the compiler needs Triton. CUDA loads and launches the resulting cubins.
"""
import ctypes as ct
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np


# The signatures and packed weights below are specific to this release.
FUSED_HASH = "7714d99d9c39cc58af9515ef106088525babd07d4013d65d6225899990a73cba"
STAGES = ("fused_reduce", "fused_encode", "fused_update", "fused_finish")


class Kernel(ct.Structure):
    _fields_ = [("cubin", ct.c_char_p), ("name", ct.c_char_p), ("args", ct.c_void_p * 20),
                ("blocks", ct.c_int), ("threads", ct.c_int), ("shared", ct.c_int)]


class Fused(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("G", "LG", "LU", "LS", "UPDATE", "LS_NEW")] + [
        ("kernels", Kernel * 4)]


def power2(n):
    return 1 << (n - 1).bit_length()


def compile_stages(source, arch, n, padded, block, rows, parts, strides, types):
    try:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except ImportError as exc:
        raise SystemExit("Install Triton to compile NeDO FP16 kernels once, or use --nedo-backend cuda.") from exc
    # Import just the fixed, hash-checked kernel definitions. The release's
    # torch module, model loader and Python launch wrapper are unnecessary.
    src = source.decode().split("def _pack_weight")[0]
    src = src.replace("import torch\n", "").replace("from ..state import History\n", "")
    constants = dict(N=n, PARTS=power2(parts), NPARTS=parts, BM=block, PADDED=padded, EPS=1.e-5)
    launches = [(parts, 4, 3), (padded//block, block//16, 1),
                (padded//block, block//16, 1), ((n+511)//512, 4, 3)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cloth_kernels.py"
        # Add per-sheet offsets before each kernel body, leaving the arithmetic
        # and the row-axis program IDs in the original kernels unchanged.
        for name in STAGES:
            start = src.index("def " + name + "(")
            body = src.index("):\n", start) + 3
            args = src[start:body].split("(", 1)[1].split(")", 1)[0].split(",")
            offsets = "".join(f"    {arg} = {arg} + tl.program_id(1) * {strides[arg]}\n"
                              for item in args if (arg := item.strip()) in strides)
            src = src[:body] + offsets + src[body:]
        path.write_text(src)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        target = GPUTarget("cuda", int(arch.removeprefix("sm_")), 32)
        for name, (blocks, warps, stages) in zip(STAGES, launches):
            kernel = getattr(module, name)
            constants["ROWS"] = rows if name == "fused_reduce" else 512
            meta = {arg: constants[arg] for arg in kernel.arg_names if arg in constants}
            arguments = [arg for arg in kernel.arg_names if arg not in meta]
            signature = {arg: "constexpr" if arg in meta else types[arg] for arg in kernel.arg_names}
            attrs = {(i,): [["tt.divisibility", 16]] for i, arg in enumerate(kernel.arg_names) if arg not in meta}
            ast = ASTSource(kernel, signature=signature, constexprs=meta, attrs=attrs)
            binary = triton.compile(ast, target=target, options={"num_warps": warps, "num_stages": stages})
            info = binary.metadata
            if getattr(info, "global_scratch_size", 0) or getattr(info, "profile_scratch_size", 0):
                raise RuntimeError("The compiled NeDO kernel requires external scratch space")
            yield (binary.name, arguments, blocks, warps*32, info.shared), binary.asm["cubin"]


def stages(root, cache, arch, n, padded, block, rows, parts, strides, types):
    key = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    path = cache / f"fused_{arch}_{n}_{block}_{key}.zip"
    if not path.exists():
        release = root.expanduser() / "nedo/nn/fused.py"
        source = release.read_bytes() if release.is_file() else b""
        if hashlib.sha256(source).hexdigest() != FUSED_HASH:
            raise SystemExit(f"Expected NeDO d858433 at {release}. Check --nedo-dir.")
        print(f"Compiling NeDO FP16 kernels for {arch}, {n} vertices per sheet...", flush=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            with zipfile.ZipFile(tmp, "w") as archive:
                info = []
                for entry, cubin in compile_stages(source, arch, n, padded, block, rows, parts, strides, types):
                    archive.writestr(entry[0], cubin)
                    info.append(entry)
                archive.writestr("kernels.json", json.dumps(info))
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    with zipfile.ZipFile(path) as archive:
        for name, arguments, blocks, threads, shared in json.loads(archive.read("kernels.json")):
            yield archive.read(name), name.encode(), arguments, blocks, threads, shared


def pack_weights(raw):
    """Transpose, pad and fold the two affine normalizations as in FusedOptimizer."""
    weights = np.frombuffer(raw, "<f4")
    offset = 0
    result = {}

    def take(*shape):
        nonlocal offset
        size = int(np.prod(shape))
        x = weights[offset:offset+size].reshape(shape)
        offset += size
        return x

    def linear(w, b, inputs, outputs, norm=None, rows=None, cols=None, dtype=np.float16):
        matrix = take(outputs, inputs).T.astype(np.float64)
        bias = take(outputs).astype(np.float64)
        if norm:
            gamma, beta = norm
            bias += beta @ matrix
            matrix *= gamma[:, None]
        result[w] = np.zeros((rows or inputs, cols or outputs), dtype)
        result[b] = np.zeros(cols or outputs, np.float32)
        result[w][:inputs, :outputs] = matrix
        result[b][:outputs] = bias

    linear("W1", "B1", 9, 96, rows=16)
    linear("W2", "B2", 96, 96)
    result["GAMMA"], result["BETA"] = take(96), take(96)
    linear("P", "BP", 96, 96)
    linear("W3", "B3", 96, 384, (take(96), take(96)))
    linear("W4", "B4", 384, 96)
    output = take(96), take(96)
    linear("D1", "BD1", 96, 96, output)
    linear("D2", "BD2", 96, 3, cols=16)
    linear("S1", "BS1", 96, 96, output, rows=128, cols=128, dtype=np.float32)
    linear("S2", "BS2", 96, 3, rows=128, cols=4, dtype=np.float32)
    if offset != weights.size:
        raise ValueError("Unexpected NeDO weight layout")
    return result


def make_fused(world, root, lib, nx, ny, ids, weights, *, adjacency=None, block=None):
    n = nx * ny
    sheets = len(ids) // n
    if sheets > 65535:
        raise ValueError("NeDO FP16 supports at most 65535 sheets on the CUDA Y grid")
    block = block or (32 if len(ids) < 12000 else 64)
    padded = (n + block - 1) // block * block
    rows = max(64, power2((n+255)//256))
    parts = (n+rows-1)//rows
    # Shared connectivity with one zero sentinel row at the end of each V.
    degree = 7 if adjacency is None else max(map(len, adjacency))
    neighbors = np.full((degree, padded), padded, np.int32)
    counts = np.ones(padded, np.int32)
    for i in range(n):
        if adjacency is not None:
            adjacent = adjacency[i]  # includes the vertex itself
        else:
            x, y = i % nx, i // nx
            adjacent = [i+dy*nx+dx for dx, dy in ((0,0), (-1,0), (1,0), (0,-1), (0,1), (-1,1), (1,-1))
                        if 0 <= x+dx < nx and 0 <= y+dy < ny]
        neighbors[:len(adjacent), i] = sorted(adjacent)
        counts[i] = len(adjacent)
    arrays = pack_weights(weights)
    arrays.update(NEIGHBORS=neighbors, BLOCK_DEGREE=counts.reshape(-1, block).max(1),
                  INV_DEGREE=1.0/counts.astype(np.float32), PIN=(ids < 0).astype(np.uint8))
    strides = dict(PIN=n, G=n*3, RAW=n*3, LG=n*3, LU=n*3, LS=3, STAT=3*power2(parts), POOL=128,
                   H0=padded*96, V=(padded+1)*96, DIRECTION=padded*4, UPDATE=n*3, LS_NEW=3)
    dtypes = dict(POOL=np.int64, H0=np.float16, V=np.float16)
    types = {np.dtype(t): code for t, code in [(np.float16, "*fp16"), (np.float32, "*fp32"),
             (np.int32, "*i32"), (np.int64, "*i64"), (np.uint8, "*u8")]}
    buffers, signature = {}, {}
    for name in sorted(arrays.keys() | strides.keys()):
        if name == "RAW":
            continue  # fused_reduce can mask the contiguous gradient in place
        data = arrays.get(name)
        dtype = np.dtype(dtypes.get(name, np.float32)) if data is None else data.dtype
        size = strides[name]*sheets*dtype.itemsize if data is None else data.nbytes
        buf = world.engine.DeviceBuffer(size, device=world.device)
        if data is not None:
            buf.upload(np.ascontiguousarray(data))
        elif name == "V":
            buf.upload(np.zeros(size//dtype.itemsize, dtype))  # zero sentinel for missing neighbors
        buffers[name], signature[name] = buf, types[dtype]
    buffers["RAW"], signature["RAW"] = buffers["G"], signature["G"]
    config = Fused(*(buffers[key].ptr for key in ("G", "LG", "LU", "LS", "UPDATE", "LS_NEW")))
    binaries = stages(root, lib.cache, lib.arch, n, padded, block, rows, parts, strides, signature)
    for i, (cubin, name, args, blocks, threads, shared) in enumerate(binaries):
        ptrs = (ct.c_void_p * 20)(*(buffers[arg].ptr for arg in args))
        config.kernels[i] = Kernel(cubin, name, ptrs, blocks, threads, shared)
    config.buffers = buffers  # referenced by the native CUDA graph for its entire lifetime
    return config
