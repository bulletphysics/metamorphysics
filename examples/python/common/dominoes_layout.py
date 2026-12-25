"""The dominoes' layout for dominoes.py and example_newton_dominoes.py: PEEL's "Dominos" (DominosConfigurable in
Pierre Terdiman's PEEL, PEEL/Src/TestScenes_Behavior.cpp) as concentric rings, or PEEL's own spiral. Y-up."""

import math

import numpy as np

HALF = (0.1, 0.5, 1.0)  # PEEL's Extents: thickness along the line, width, height
INNER_RADIUS = 10.0  # PEEL's circle presets
SPACING = 2.0 * math.pi * INNER_RADIUS / 128  # along a ring: PEEL's 128 on a radius of 10, 0.49
RING_GAP = 2.0  # between rings; dominoes fall along their ring, so 2x their 1.0 width is room enough

#   PEEL's "Dominos" preset (DominosConfigurable, TestScenes_Behavior.cpp), for --spiral.
SPIRAL_RADIUS = 40.0
SPIRAL_PER_ROUND = 200
SPIRAL_SHRINK = 0.05
SPIRAL_MAX_ROUNDS = 16  # PEEL's default; one more and the inner end overlaps


def rings(args):
    """One scene's dominoes: (position, rotation matrix, pushed, ring) per
    domino, the rings centred on the origin, each domino standing across its
    ring and facing along it."""
    up = np.array([0.0, 1.0, 0.0])
    out = []
    for ring in range(args.rounds):
        radius = INNER_RADIUS + ring * RING_GAP
        n = max(3, int(round(2.0 * math.pi * radius / SPACING)))
        for i in range(n):
            a = 2.0 * math.pi * i / n
            pos = np.array([radius * math.cos(a), HALF[2], radius * math.sin(a)])
            #   Local x (the thin axis) along the ring, z up; y completes the frame.
            d = np.array([-math.sin(a), 0.0, math.cos(a)])
            rot = np.stack([d, np.cross(up, d), up], axis=1)  # columns: local x, y, z in world space
            out.append((pos, rot, i == 0 and (args.push_line or ring == 0), ring))
    return out


def spiral(args):
    """PEEL's layout, as its Setup builds it: (position, rotation matrix, pushed,
    round) per domino. Positions follow a circle of 200 points scaled down a
    little after every domino; each faces the next point of the unscaled circle."""
    n = SPIRAL_PER_ROUND
    angles = 2.0 * math.pi * np.arange(n) / n  # GenerateCirclePts
    circle = np.stack([np.cos(angles) * SPIRAL_RADIUS, np.zeros(n), np.sin(angles) * SPIRAL_RADIUS], axis=1)
    up = np.array([0.0, 1.0, 0.0])
    out = []
    scale = 1.0
    for j in range(args.rounds):
        for i in range(n):
            pos = circle[i] * scale + np.array([0.0, HALF[2], 0.0])
            scale -= SPIRAL_SHRINK / n
            d = circle[(i + 1) % n] - circle[i]
            d /= np.linalg.norm(d)
            rot = np.stack([d, np.cross(up, d), up], axis=1)
            out.append((pos, rot, i == 0 and (args.push_line or j == 0), j))
    return out


def quat_from_matrix(m):
    """(x, y, z, w) of a proper rotation matrix."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2.0
        return [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return q
