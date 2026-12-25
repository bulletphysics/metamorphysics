#!/usr/bin/env python3
"""Run a Python example with this dashboard's extension, even with editable installs."""
import importlib.machinery
import importlib.util
from pathlib import Path
import runpy
import shlex
import sys


def example_command(command):
    args = shlex.split(command)
    if args and args[0] in ("python", "python3", sys.executable):
        return [sys.executable, str(Path(__file__).resolve()), *args[1:]]
    return args


def main():
    build = Path(__file__).resolve().parent / "build"
    spec = importlib.machinery.PathFinder.find_spec("metamorphysics", [str(build)])
    if spec is None:
        sys.exit(f"No metamorphysics extension in {build}; run run_benchmarks.py without --no-build.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["metamorphysics"] = module
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
