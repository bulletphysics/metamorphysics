"""Self-describing CLI & runtime capability probe for Bullet 4 — Metamorphysics.

Usage:
    metamorphysics --describe
    metamorphysics --describe --json
    python -m metamorphysics.cli --describe
    python -m metamorphysics.cli --describe --json

Python API:
    import metamorphysics as mmp
    info = mmp.describe()
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import sys
from typing import Any, Dict, List


def _pkg_version(mmp=None) -> str:
    if mmp is not None and hasattr(mmp, "__version__"):
        return str(getattr(mmp, "__version__"))
    try:
        return importlib.metadata.version("metamorphysics")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _probe_gpus(mmp) -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    if not hasattr(mmp, "device_count"):
        return gpus
    try:
        count = int(mmp.device_count())
    except Exception:
        return gpus
    for idx in range(count):
        entry: Dict[str, Any] = {"index": idx}
        try:
            entry["name"] = str(mmp.device_name(idx))
        except Exception:
            entry["name"] = "unknown"
        try:
            mem = mmp.device_memory(idx)
            entry["total_mem_gb"] = round(mem["total"] / (1024 ** 3), 2)
            entry["free_mem_gb"] = round(mem["free"] / (1024 ** 3), 2)
        except Exception:
            pass
        gpus.append(entry)
    return gpus


def _probe_ppo(mmp) -> Dict[str, Any]:
    try:
        ppo_mod = importlib.import_module("metamorphysics.ppo")
        info = dict(ppo_mod.describe())
        info["available"] = True
        return info
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _probe_tds() -> Dict[str, Any]:
    for mod_name in ("metamorphysics.tds_bake", "tds_bake"):
        try:
            mod = importlib.import_module(mod_name)
            path = getattr(mod, "__file__", None)
            has_coop = False
            has_wgsl = False
            try:
                importlib.import_module(mod_name + ".coop")
                has_coop = True
            except Exception:
                pass
            try:
                importlib.import_module(mod_name + ".wgsl")
                has_wgsl = True
            except Exception:
                pass
            return {
                "available": True,
                "module": mod_name,
                "path": path,
                "coop_primal_newton": has_coop,
                "wgsl_exporter": has_wgsl,
            }
        except Exception:
            continue
    return {"available": False}


def _probe_layouts(mmp, include_fields: bool) -> Dict[str, Any]:
    raw = getattr(mmp, "struct_layout", None)
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    for key, val in raw.items():
        if not key.startswith("b4_"):
            continue
        if include_fields:
            out[key] = val
        elif isinstance(val, dict):
            out[key] = {"size": val.get("size")}
    return out


def describe(include_layouts: bool = True) -> Dict[str, Any]:
    """Return a structured dictionary describing this Metamorphysics / Bullet 4 installation."""
    import metamorphysics as mmp

    has_cpu_engine = False
    try:
        importlib.import_module("metamorphysics_cpu")
        has_cpu_engine = True
    except Exception:
        has_cpu_engine = bool(getattr(mmp, "__file__", "").endswith(".py"))

    gpus = _probe_gpus(mmp)
    has_cuda = len(gpus) > 0 and not getattr(mmp, "__file__", "").endswith(".py")
    ppo_info = _probe_ppo(mmp)
    tds_info = _probe_tds()

    cpu_opts: Dict[str, Any] = {}
    if hasattr(mmp, "cpu_options"):
        try:
            cpu_opts = dict(mmp.cpu_options())
        except Exception:
            pass

    det = False
    if hasattr(mmp, "is_cross_platform_deterministic"):
        try:
            det = bool(mmp.is_cross_platform_deterministic())
        except Exception:
            pass

    return {
        "package": "metamorphysics",
        "version": _pkg_version(mmp),
        "bullet4_version": str(getattr(mmp, "__bullet4_version__", "unknown")),
        "paper": "https://arxiv.org/abs/2612.29337",
        "repositories": {
            "bullet4": "https://github.com/bulletphysics/bullet4",
            "tiny_differentiable_simulator": "https://github.com/bulletphysics/tiny-differentiable-simulator",
            "metamorphysics": "https://github.com/bulletphysics/metamorphysics",
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "module_path": getattr(mmp, "__file__", None),
        "backends": {
            "cuda": has_cuda,
            "cpu": has_cpu_engine,
            "cross_platform_deterministic": det,
            "cpu_options": cpu_opts,
        },
        "gpus": gpus,
        "solvers": {
            "bullet4_pgs": True,
            "bullet4_articulated_primal_newton": True,
            "mmp_ppo": ppo_info,
            "tds_bake": tds_info,
        },
        "struct_layouts": _probe_layouts(mmp, include_fields=include_layouts),
    }


def format_text(info: Dict[str, Any]) -> str:
    """Format `describe()` output as a concise, readable summary."""
    lines = [
        f"Bullet 4 ({info.get('bullet4_version', 'unknown')}) — Metamorphysics v{info['version']} ({info['paper']})",
        f"  Python / Platform : {info['python']} / {info['platform']}",
        f"  Module            : {info['module_path']}",
        (
            f"  Backends          : CUDA={'yes' if info['backends']['cuda'] else 'no'}, "
            f"CPU={'yes' if info['backends']['cpu'] else 'no'}, "
            f"Cross-Platform Deterministic={'ON' if info['backends']['cross_platform_deterministic'] else 'OFF'}"
        ),
    ]
    if info["gpus"]:
        for g in info["gpus"]:
            mem = f" ({g['total_mem_gb']} GB)" if "total_mem_gb" in g else ""
            lines.append(f"  GPU [{g['index']}]           : {g['name']}{mem}")
    else:
        lines.append("  GPUs              : none detected")

    ppo = info["solvers"]["mmp_ppo"]
    if ppo.get("available"):
        lines.append(
            f"  mmp_ppo           : available (arch={ppo.get('gpu_arch')}, "
            f"bf16={ppo.get('bf16_supported')}, cutlass={'yes' if ppo.get('cutlass_include') else 'no'}, "
            f"nccl={'yes' if ppo.get('nccl_lib') else 'no'})"
        )
    else:
        lines.append(f"  mmp_ppo           : unavailable ({ppo.get('reason', 'not built')})")

    tds = info["solvers"]["tds_bake"]
    if tds.get("available"):
        lines.append(
            f"  tds_bake          : available ({tds.get('module')}, "
            f"coop={tds.get('coop_primal_newton')}, wgsl={tds.get('wgsl_exporter')})"
        )
    else:
        lines.append("  tds_bake          : not bundled (install pytinydiffsim or build with -DMMP_BUILD_TDS=ON)")

    layouts = info.get("struct_layouts") or {}
    if layouts:
        summary = ", ".join(f"{k}={v['size']}B" for k, v in layouts.items() if isinstance(v, dict) and "size" in v)
        lines.append(f"  Bullet 4 structs  : {summary}")

    lines.append("  Repos             : bulletphysics/bullet4 | bulletphysics/tiny-differentiable-simulator | bulletphysics/metamorphysics")
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="metamorphysics",
        description="Bullet 4 — Metamorphysics CLI & capability introspection",
    )
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Print runtime backends, GPUs, CUTLASS/mmp_ppo, TDS, and Bullet 4 struct layouts",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON (for coding agents and scripts)",
    )
    parser.add_argument(
        "--no-layouts",
        action="store_true",
        help="Omit detailed per-field byte offsets from struct_layouts",
    )
    args = parser.parse_args(argv)
    info = describe(include_layouts=not args.no_layouts)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(format_text(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
