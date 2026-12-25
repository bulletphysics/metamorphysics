"""Warns when the metamorphysics module imported is older than the native sources of this tree.

Set MMP_NO_STALE_CHECK=1 to skip the check.
"""
import os
import sys
import time

_SUFFIXES = (".cu", ".cuh", ".cpp", ".h")


def newest_source():
    """(modification time, path) of the newest native source in bindings/ and sibling bullet4/src/."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.normpath(os.path.join(here, "..", "..", ".."))
    roots = [
        os.path.join(repo, "bindings"),
        os.path.normpath(os.path.join(repo, "third_party", "bullet4", "src")),
        os.path.normpath(os.path.join(repo, "..", "bullet4", "src")),
    ]
    newest = (0.0, None)
    for src in roots:
        if not os.path.isdir(src):
            continue
        for root, _, files in os.walk(src):
            for f in files:
                if f.endswith(_SUFFIXES) and f != "browser_module.cpp":
                    path = os.path.join(root, f)
                    newest = max(newest, (os.path.getmtime(path), path))
    return newest


def require_not_imported_elsewhere(directory):
    """Fails if metamorphysics was already imported from outside directory, which --module-dir names."""
    loaded = sys.modules.get("metamorphysics")
    origin = getattr(loaded, "__file__", None)
    if loaded is None:
        return
    if origin is None or os.path.dirname(os.path.realpath(origin)) != os.path.realpath(directory):
        raise RuntimeError(
            "--module-dir %s: metamorphysics was already imported from %s. A module imported "
            "earlier imports it at its top level; import it lazily instead." % (directory, origin)
        )


def rebuild_command(module):
    """The command that brings module up to date."""
    directory = os.path.dirname(os.path.abspath(getattr(module, "__file__", None) or "."))
    if os.path.isfile(os.path.join(directory, "CMakeCache.txt")):
        return "cmake --build %s -j" % directory
    return "pip install --no-build-isolation -e .   (from the repository root)"


def warn_if_stale(module):
    """Prints a warning if module (metamorphysics) was built before the newest native source changed."""
    if os.environ.get("MMP_NO_STALE_CHECK") or not getattr(module, "__file__", None):
        return
    try:
        built = os.path.getmtime(module.__file__)
        changed, path = newest_source()
    except OSError:
        return
    if path is None or changed <= built + 2.0:
        return
    stamp = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
    print(
        "warning: metamorphysics (built %s, %s) is older than its sources (%s changed %s).\n"
        "  It does not rebuild by itself; rebuild it with\n"
        "    %s\n"
        "  MMP_NO_STALE_CHECK=1 skips this check."
        % (stamp(built), module.__file__, os.path.relpath(path), stamp(changed), rebuild_command(module)),
        file=sys.stderr,
        flush=True,
    )
