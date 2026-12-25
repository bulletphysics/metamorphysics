"""Shared asset lookup, extension loading, and bundled viewer selection for examples."""
import importlib
import importlib.machinery
import importlib.util
from importlib.util import find_spec
from pathlib import Path
import sys

EXAMPLES_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXAMPLES_DIR.parent.parent


def asset(name):
    """Locate shared example assets in examples/python/assets/, sponge/assets/, or repo assets/."""
    for base in (EXAMPLES_DIR / "assets", EXAMPLES_DIR / "sponge" / "assets", REPO_ROOT / "assets"):
        candidate = base / name
        if candidate.exists():
            return candidate
    return EXAMPLES_DIR / "assets" / name


def tiny_viewer():
    if find_spec("metamorphysics.pytinyopengl3") is not None:
        from metamorphysics import pytinyopengl3
    else:
        if find_spec("pytinyopengl3") is None:
            raise SystemExit(
                "Install the matching metamorphysics build with bundled pytinyopengl3 "
                "for the viewer, or run with --headless / --check."
            )
        import pytinyopengl3
    return pytinyopengl3


def load_extension(module_dir=None, *, require_dvi=False):
    """Load metamorphysics (or metamorphysics_cpu), optionally from an explicit build directory."""
    import mmp_backend
    import module_check

    if module_dir is None:
        module = mmp_backend.load()
    else:
        directory = str(Path(module_dir).resolve())
        spec = importlib.machinery.PathFinder.find_spec(mmp_backend.module_name(), [directory])
        if spec is None:
            raise ImportError(f"No metamorphysics extension in {directory}")
        module_check.require_not_imported_elsewhere(directory)
        loaded = sys.modules.get("metamorphysics")
        if loaded is not None:
            module = loaded
        else:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
    if require_dvi and not hasattr(module.World, "set_dvi"):
        raise RuntimeError(
            f"Loaded an older metamorphysics extension without DVI support: {module.__file__}. "
            "Rebuild/reinstall metamorphysics, or pass --module-dir."
        )
    sys.modules["metamorphysics"] = module
    return module
