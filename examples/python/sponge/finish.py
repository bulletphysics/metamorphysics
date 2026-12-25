"""Display materials for the Wuji Hand 2 right-hand STLs and marble tabletop."""

from pathlib import Path

import numpy as np

# RGB, specular model, roughness. Only the motor barrels and caps are polished metal.
LOOK = {
    "mount": ((0.13, 0.14, 0.15), "matte", 0),
    "rubber": ((0.115, 0.125, 0.135), "matte", 0),
    "palm": ((0.46, 0.47, 0.49), "satin", 0.18),
    "blue": ((0.072, 0.31, 0.54), "coat", 0.035),
    "motor": ((0.76, 0.77, 0.79), "metal", 0.073),
    "cap": ((0.9, 0.91, 0.93), "metal", 0.081),
    "flex": ((0.95, 0.38, 0.068), "satin", 0.1),
    "trace": ((0.93, 0.49, 0.12), "satin", 0.08),
}


def faces(grid):
    n, m = grid.shape[:2]
    i = np.arange(n * m).reshape(n, m)[:-1, :-1].reshape(-1, 1)
    return grid.reshape(-1, 3)[(i + np.array([0, m, m + 1, 0, m + 1, 1])).ravel()]


def disc(x, y, z, radius, rise=0):
    a = np.linspace(0, 2 * np.pi, 49)
    ring = np.array([x + radius * np.cos(a), y + a * 0, z + radius * np.sin(a)]).T
    return np.stack(
        [np.broadcast_to([x, y - rise, z], ring[:-1].shape), ring[:-1], ring[1:]], 1
    ).reshape(-1, 3)


def accents(name):
    # Dimensions in local millimetres. Flex tails curve around the dorsal side
    # of each hinge and stop at the boot. These approximate visible details.
    thumb = "thumb" in name
    if name.endswith("_proximal"):
        z = -14.5
        y = -10.63 if thumb else -9.63
        yield "mount", disc(0, y, z, 6.25)
        yield "cap", disc(0, y - 0.12, z, 5.26, 0.94)
        for x in (-3.4, 3.4):
            yield "rubber", disc(x, y - 0.59, z, 0.69)
    if not name.endswith(("_proximal", "_middle", "_distal")):
        return
    r = 7.35 if not thumb else 7.68
    ang = np.linspace(1.14, -0.65, 21)
    yz = np.column_stack([-r * np.cos(ang), r * np.sin(ang)])
    end = -7.4 if name.endswith("_proximal") else -9.2
    yz = np.vstack([yz, [-r - 0.36, end]])
    for mat, x, width, dy in [
        ("mount", 0, 3.85, 0),
        ("flex", 0, 2.65, -0.095),
        ("trace", -0.68, 0.22, -0.143),
        ("trace", 0.68, 0.22, -0.143),
    ]:
        arc = np.zeros((len(yz), 2, 3))
        arc[:, :, 0] = [x - width / 2, x + width / 2]
        arc[:, :, 1:] = yz[:, None, :] + [dy, 0]
        yield mat, faces(arc)


def wuji_parts(file, vertices):
    name = Path(file).stem
    if "tip_sensor" in name or name in ("r_mount", "r_wrist"):
        key = {"r_mount": "mount", "r_wrist": "palm"}.get(name, "rubber")
        yield key, vertices
        return
    tri = vertices.reshape(-1, 3, 3)
    z = tri[:, :, 2].mean(1) * 1000
    motor = np.zeros(len(z), bool)
    thumb = "thumb" in name
    if name.endswith("_proximal_abd"):
        motor = (z < -6.8) & (z > (-25.0 if thumb else -30.3))
    elif name.endswith("_middle"):
        motor = (z < -6.8) & (z > (-27.5 if thumb else -22.0))
    elif name.endswith("_distal"):
        yield "rubber", tri[z < -7.2].reshape(-1, 3)
        tri = tri[z >= -7.2]
        motor = np.zeros(len(tri), bool)
    if motor.any():
        yield "motor", tri[motor].reshape(-1, 3)
    yield "blue", tri[~motor].reshape(-1, 3)
    for label, mm in accents(name):
        yield label, (mm * 0.001).astype(np.float32)


def mesh_shape(r, p, v, finish=None):
    tri = v.reshape(-1, 3, 3)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
    rows = np.c_[v, np.ones(len(v)), np.repeat(normal, 3, axis=0), np.zeros((len(v), 2))].astype(
        np.float32
    )
    shape = r.register_shape(rows.ravel(), np.arange(len(v), dtype=np.int32), -1, True)
    if finish:
        _, model, fuzz = LOOK[finish]
        if model == "metal":
            r.set_shape_material(shape, p.MATERIAL_METAL, fuzz)
        elif model in ("satin", "coat"):
            r.set_shape_coat(shape, 0.19 if model == "coat" else 0.068, fuzz, 0.83)
    return shape


def procedural_marble(size=512):
    """Lightweight procedural veined marble fallback when marble.png or Pillow is absent."""
    u = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32)
    x, y = np.meshgrid(u, u)
    warp = (
        0.55 * np.sin(2.0 * x + 1.0 * y)
        + 0.30 * np.sin(3.0 * x - 2.0 * y + 0.7)
        + 0.18 * np.sin(5.0 * x + 4.0 * y + 1.9)
        + 0.10 * np.sin(9.0 * x - 7.0 * y + 0.3)
    )
    vein = np.abs(np.sin(2.0 * x + y + 1.6 * warp)) ** 0.35
    fine = np.abs(np.sin(4.0 * x - 3.0 * y + 2.2 * warp)) ** 0.25
    shade = np.clip(0.70 + 0.22 * vein + 0.06 * fine, 0.0, 1.0)
    rgb = np.stack([shade * 0.94, shade * 0.95, shade * 0.97], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def marble(r, texture, z=0.01):
    """Eight 10 cm tiles. TinyPathTracer clear coat as in MicroDuck."""
    rows = np.array(
        [
            [a, b, z, 1, 0, 0, 1, a / 0.8 + 0.047, b / 0.8 + 0.069]
            for a, b in ((-5, -5), (5, -5), (5, 5), (-5, 5))
        ],
        np.float32,
    )
    shape = r.register_shape(rows.ravel(), np.array([0, 1, 2, 0, 2, 3], np.int32), texture, True)
    r.set_shape_coat(shape, 0.56, 0.006, 0.93)
    return shape
