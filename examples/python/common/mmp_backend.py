"""The examples' choice of engine, and drawing a world on either.

A world runs on a CUDA device or on the CPU, chosen per world (world_frontend.py):

    world = metamorphysics.World(..., device="cpu")     # or "cuda", "cuda:1", 1; world.to("cpu") moves it

The examples take --cpu for that (device() below, or multigpu.py's --gpus cpu).

load() imports metamorphysics: the CUDA module, which has both engines (the CPU engine, metamorphysics_cpu, is built
beside it). Where only the CPU engine was built (-DMMP_CPU=ON, no CUDA toolkit), it is metamorphysics_cpu, which then
is also `metamorphysics` for the rest of the program (sys.modules), so the modules a script imports afterwards -
picking.py, robots.py, ... - use it with no change. sync_transforms() draws a world's bodies on either engine
(viewer_sync.py draws any world on whatever device it is on, and moves it).
"""
import importlib
import importlib.util
import sys

CPU_MODULE = "metamorphysics_cpu"


def wants_cpu():
    """--cpu on the command line."""
    return "--cpu" in sys.argv[1:]


def device():
    """The device a script's worlds ask for: 'cpu' with --cpu, else None (a CUDA device if there is one)."""
    return "cpu" if wants_cpu() else None


def module_name():
    """The module load() imports: metamorphysics, or where only the CPU engine is built, metamorphysics_cpu."""
    if importlib.util.find_spec("metamorphysics") is not None:
        return "metamorphysics"
    return CPU_MODULE


def load():
    """metamorphysics, or where only the CPU engine was built, metamorphysics_cpu as `metamorphysics`."""
    try:
        return importlib.import_module("metamorphysics")
    except ImportError as cuda_error:
        try:
            module = importlib.import_module(CPU_MODULE)
        except ImportError:
            raise cuda_error from None
        sys.modules["metamorphysics"] = module
        return module


def on_cpu(world=None):
    """Whether world (a World) runs on the CPU engine; without one, whether the loaded module is the CPU engine's."""
    if world is not None:
        return getattr(world, "backend", None) == "cpu"
    return getattr(sys.modules.get("metamorphysics"), "backend", "cuda") == "cpu"


def sync_transforms(app, world, first_instance=0):
    """Moves a pytinyopengl3 app's instances to the world's bodies: body i is instance first_instance + i, whatever
    device the world is on now (viewer_sync.draw: CUDA/OpenGL interop on the GPU OpenGL renders on; on the CPU the
    same sync writes host arrays, which go into the renderer's instance buffer and up to OpenGL)."""
    import viewer_sync
    viewer_sync.draw(app, world, first_instance)
