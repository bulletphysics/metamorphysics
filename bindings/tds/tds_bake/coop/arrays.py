"""The arrays that CoopKernel.step takes: float32, a row of worlds for every coordinate, from any library.

GPU arrays are read through __cuda_array_interface__ (PyTorch, Warp, CuPy), CPU arrays through __array_interface__ (NumPy, Warp;
PyTorch by way of NumPy). Nothing is copied and no library is imported.
"""

import sys


def library(x):
    return type(x).__module__.partition(".")[0]


def rows(name, x, gpu, count, worlds=None, stride=None, written=False):
    """(address, worlds, stride) of an array of at least `count` rows; stride: the floats from a row to the next.
    worlds, stride: what the other arrays of the call have."""
    kind = "__cuda_array_interface__" if gpu else "__array_interface__"
    try:
        a = getattr(x.numpy() if library(x) == "torch" and not gpu else x, kind)  # (numpy() shares the memory)
    except Exception as e:  # (PyTorch raises TypeError or RuntimeError for a tensor on the other side)
        raise TypeError(f"{name}: expected {'a CUDA' if gpu else 'a CPU'} array ({kind}), got {type(x).__module__}.{type(x).__name__}") from e
    if a["typestr"] != "<f4":
        raise TypeError(f"{name}: expected float32, got {a['typestr']}")
    address, readonly = a["data"]
    if written and readonly:
        raise ValueError(f"{name}: this array is read-only")
    shape = tuple(a["shape"])
    if len(shape) == 1 and count == 1:
        shape = (1, *shape)
    if len(shape) != 2 or shape[0] < count or worlds not in (None, shape[1]):
        raise ValueError(f"{name}: expected the shape ({count}, {worlds or 'worlds'}), got {tuple(a['shape'])}")
    steps = a.get("strides") or (4 * shape[1], 4)
    if steps[-1] != 4 and shape[1] > 1:
        raise ValueError(f"{name}: the values of a row must be next to each other (a transposed array? copy it)")
    own = steps[0] // 4 if len(steps) == 2 and shape[0] > 1 else stride or shape[1]
    if stride not in (None, own):
        raise ValueError(f"{name}: its rows are {own} floats apart, those of the first array {stride}")
    return address, shape[1], own


def stream(x):
    """The CUDA stream that x's library uses now. A step launched there runs in order with the library's own kernels, and
    becomes part of the graph that the library is capturing."""
    named = x.__cuda_array_interface__.get("stream")  # version 3 of the interface (CuPy)
    if named:
        return named
    if library(x) == "torch":
        return sys.modules["torch"].cuda.current_stream(x.device).cuda_stream
    if library(x) == "warp":
        return x.device.stream.cuda_stream
    return 0  # the default stream
