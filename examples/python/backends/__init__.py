"""Optional multi-engine physics backends for side-by-side comparison and stage mixing.

Disabled by default: Newton Physics (STEEL, MuJoCo-Warp) and Warp are only imported
when explicitly requested via `create_backend(...)` or `available_backends(include_optional=True)`.
"""
from __future__ import annotations

import importlib.util

from .protocol import PhysicsBackend, SceneSpec, ShapeSpec, StageTimings


def has_newton() -> bool:
    return importlib.util.find_spec("newton") is not None and importlib.util.find_spec("warp") is not None


def has_mujoco_warp() -> bool:
    return (
        importlib.util.find_spec("mujoco") is not None
        and importlib.util.find_spec("mujoco_warp") is not None
        and importlib.util.find_spec("warp") is not None
    )


def available_backends(include_optional: bool = True) -> list[str]:
    names = ["bullet4_pgs", "bullet4_primal_newton"]
    if include_optional:
        if has_newton():
            names.append("newton_steel")
        if has_mujoco_warp():
            names.append("mujoco_warp")
    return names


def create_backend(name: str, **kwargs) -> PhysicsBackend:
    if name in ("bullet4", "bullet4_pgs"):
        from .bullet4_backend import Bullet4Backend
        return Bullet4Backend(solver="pgs", **kwargs)
    if name == "bullet4_primal_newton":
        from .bullet4_backend import Bullet4Backend
        return Bullet4Backend(solver="primal_newton", **kwargs)
    if name == "newton_steel":
        from .newton_backend import NewtonBackend
        return NewtonBackend(solver="steel", **kwargs)
    if name == "mujoco_warp":
        from .mujoco_warp_backend import MuJoCoWarpBackend
        return MuJoCoWarpBackend(**kwargs)
    raise ValueError(f"Unknown physics backend: {name!r} (available: {available_backends()})")


__all__ = [
    "PhysicsBackend",
    "SceneSpec",
    "ShapeSpec",
    "StageTimings",
    "available_backends",
    "create_backend",
    "has_mujoco_warp",
    "has_newton",
]
