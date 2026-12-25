"""Mesh and unit-sphere vertex buffers (9 floats/vertex) for pytinyopengl3 and b4_browser."""
import math
import numpy as np


def _vertex(px, py, pz, nx, ny, nz, u=0.0, v=0.0):
    return [float(px), float(py), float(pz), 0.0, float(nx), float(ny), float(nz), float(u), float(v)]


def mesh_render_data(verts, idx, shared=False):
    """Build 9-float/vertex buffers (x y z 0 nx ny nz u v) and int32 triangle indices."""
    p = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    tri = np.asarray(idx, dtype=np.int64).reshape(-1, 3)
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    n = np.cross(b - a, c - a)
    if shared:
        vn = np.stack(
            [sum(np.bincount(tri[:, corner], weights=n[:, axis], minlength=len(p)) for corner in range(3))
             for axis in range(3)],
            axis=1,
        )
        length = np.linalg.norm(vn, axis=1)
        ok = length > 1e-12
        vn[ok] /= length[ok, None]
        vn[~ok] = (0.0, 1.0, 0.0)
        out = np.zeros((len(p), 9), dtype=np.float32)
        out[:, :3], out[:, 4:7] = p, vn
        return out.reshape(-1).tolist(), tri.astype(np.int32).reshape(-1).tolist()
    length = np.linalg.norm(n, axis=1)
    ok = length > 1e-12
    n[ok] /= length[ok, None]
    n[~ok] = (0.0, 1.0, 0.0)
    out = np.zeros((len(tri), 3, 9), dtype=np.float32)
    out[:, 0, :3], out[:, 1, :3], out[:, 2, :3] = a, b, c
    out[:, :, 4:7] = n[:, None, :]
    return out.reshape(-1).tolist(), np.arange(3 * len(tri), dtype=np.int32).tolist()


def sphere_render_data(rings=16, sectors=32):
    """A unit UV sphere with 9-float/vertex layout."""
    out_v, out_i = [], []
    for i in range(rings + 1):
        phi = math.pi * i / rings
        for j in range(sectors + 1):
            theta = 2.0 * math.pi * j / sectors
            x = math.sin(phi) * math.cos(theta)
            y = math.cos(phi)
            z = math.sin(phi) * math.sin(theta)
            out_v.extend(_vertex(x, y, z, x, y, z, j / sectors, i / rings))
    for i in range(rings):
        for j in range(sectors):
            a = i * (sectors + 1) + j
            b = a + sectors + 1
            out_i.extend([a, a + 1, b, a + 1, b + 1, b])
    return out_v, out_i
