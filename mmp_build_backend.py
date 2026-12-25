"""PEP 517 build backend for metamorphysics: CMake + Python stdlib, no scikit-build.

Supports both `pip install -e .` (editable .pth pointing at build/<tag>/) and `pip install .` (wheel).
Extra CMake arguments go in CMAKE_ARGS or pip `-C cmake-args="..."` (e.g. `-DB4_CPU=ON`,
`-DB4_CROSS_PLATFORM_DETERMINISTIC=ON`, `-DB4_DIR=/path/to/bullet4`).
"""
from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import zipfile
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib


MIN_CMAKE = (3, 24)
_HERE = Path(__file__).resolve().parent
_PYTHON_MODULES = ("cli.py", "robots.py", "tds_coupling.py", "aruco.py", "aruco.cu")
_CPU_SHIM = (
    b"from metamorphysics_cpu import *\n"
    b"from metamorphysics_cpu import __path__, __getattr__, __version__, __bullet4_version__\n",
    0o644,
)


def get_requires_for_build_wheel(config_settings=None):
    return _tool_requirements(config_settings)


def get_requires_for_build_editable(config_settings=None):
    return _tool_requirements(config_settings)


def get_requires_for_build_sdist(config_settings=None):
    return []


def _tool_requirements(config_settings):
    requires = []
    version = _version(shutil.which("cmake"))
    if version is None or version < MIN_CMAKE:
        requires.append("cmake>={}.{}".format(*MIN_CMAKE))
    if (
        os.name != "nt"
        and _generator(_build_dir(config_settings)).startswith("Ninja")
        and _version(shutil.which("ninja")) is None
    ):
        requires.append("ninja")
    return requires


def _cmake_options(build: Path):
    cache = (build / "CMakeCache.txt").read_text(errors="replace").splitlines()
    return {
        line.split(":", 1)[0]
        for line in cache
        if ":BOOL=" in line and line.rsplit("=", 1)[-1].upper() in ("ON", "YES", "1", "TRUE")
    }


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    module = _build(config_settings)
    enabled = _cmake_options(_build_dir(config_settings))
    cpu_only = "B4_CPU" in enabled or "MMP_CPU" in enabled
    files = {module.name: (module.read_bytes(), 0o755)}
    if cpu_only:
        files["metamorphysics.py"] = _CPU_SHIM
    cpu = module.with_name("metamorphysics_cpu" + sysconfig.get_config_var("EXT_SUFFIX"))
    if cpu != module and cpu.is_file() and "MMP_BUILD_CPU_ENGINE" in enabled:
        files[cpu.name] = (cpu.read_bytes(), 0o755)
    browser = module.with_name("b4_browser" + sysconfig.get_config_var("EXT_SUFFIX"))
    if browser.is_file() and "MMP_BUILD_BROWSER" in enabled:
        files[browser.name] = (browser.read_bytes(), 0o755)
    private = module.parent / "_mmp_modules"
    if private.is_dir():
        for path in sorted(private.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(private).as_posix()
            is_ppo = path.relative_to(private).parts[0] == "ppo"
            if is_ppo and ("MMP_BUILD_PPO" not in enabled or cpu_only):
                continue
            if not is_ppo and rel not in _PYTHON_MODULES and "MMP_BUILD_TDS" not in enabled:
                continue
            mode = 0o755 if path.suffix in (".so", ".dll", ".dylib") else 0o644
            files[path.relative_to(module.parent).as_posix()] = (path.read_bytes(), mode)
    return _write_wheel(wheel_directory, files)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    module = _build(config_settings)
    enabled = _cmake_options(_build_dir(config_settings))
    files = {"_metamorphysics_editable.pth": (f"{module.parent}\n".encode(), 0o644)}
    if "B4_CPU" in enabled or "MMP_CPU" in enabled:
        files["metamorphysics.py"] = _CPU_SHIM
    return _write_wheel(wheel_directory, files)


_SDIST_SKIP_DIRS = frozenset({
    ".git", ".pytest_cache", "__pycache__", "build", "dist", "logs", ".build", ".eggs",
})
_SDIST_SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".so", ".dll", ".dylib", ".o", ".a", ".lib", ".whl"})
_SDIST_TOP_FILES = (
    "pyproject.toml", "mmp_build_backend.py", "CMakeLists.txt", "VERSION",
    "README.md", "AGENTS.md", "CLAUDE.md", "llms.txt", "requirements.txt",
    "docs/metamorphysics_quickstart_guide.md", "docs/llms.txt",
    "docs/architecture.md", "docs/pybullet_metamorphysics_migration_guide.md",
)
_SDIST_SUBDIRS = ("bindings", "python", "mmp_ppo", "recipes", "skills", "examples", "tests")
_B4_TOP_FILES = ("LICENSE", "README.md", "AGENTS.md", "CMakeLists.txt", "VERSION")
_B4_SUBDIRS = (
    "LICENSES", "src", "third_party", "extras/mmp_ppo",
    "examples/common", "examples/visualizer", "examples/browser", "examples/cpp_rl",
    "examples/sponge", "examples/assets/sdf_dcd", "examples/nist_nutbolt/data",
)
_TDS_TOP_FILES = ("LICENSE", "README.md", "examples/opengl_urdf_visualizer.h", "data/__init__.py")
_TDS_SUBDIRS = (
    "src",
    "third_party/CppAD",
    "third_party/CppADCodeGen",
    "third_party/eigen3",
    "third_party/nlohmann",
    "third_party/patches",
    "third_party/tinyxml2",
    "third_party/tinyobjloader",
    "third_party/stb_image",
    "data/unitree_g1",
    "data/laikago",
    "data/piper",
)


def _skip_sdist_part(part: str) -> bool:
    return part in _SDIST_SKIP_DIRS or part.startswith("build-") or part.endswith(".egg-info")


def _iter_tree(root: Path, top_files, subdirs):
    for name in top_files:
        p = root / name
        if p.is_file():
            yield p.relative_to(root).as_posix(), p
    for sub in subdirs:
        base = root / sub
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not _skip_sdist_part(d))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix in _SDIST_SKIP_SUFFIXES or fn.startswith("."):
                    continue
                if p.is_file():
                    yield p.relative_to(root).as_posix(), p


def _bullet4_dir(config_settings=None) -> Path:
    extra = shlex.split(os.environ.get("CMAKE_ARGS", "")) + shlex.split(_setting(config_settings, "cmake-args"))
    candidates = []
    for arg in extra:
        m = re.match(r"-DB4_DIR(?::\w+)?=(.+)", arg)
        if m:
            candidates.append(Path(m.group(1)))
    if _setting(config_settings, "b4-dir"):
        candidates.append(Path(_setting(config_settings, "b4-dir")))
    if os.environ.get("B4_DIR"):
        candidates.append(Path(os.environ["B4_DIR"]))
    candidates += [_HERE / "third_party" / "bullet4", _HERE.parent / "bullet4"]
    for c in candidates:
        resolved = c.resolve()
        if (resolved / "src" / "bullet4" / "CMakeLists.txt").is_file():
            return resolved
    raise RuntimeError(
        "Could not locate Bullet 4 sources for sdist. Place Bullet 4 at third_party/bullet4, "
        "../bullet4, or set B4_DIR=/path/to/bullet4."
    )


def _tds_dir(config_settings=None) -> Path | None:
    extra = shlex.split(os.environ.get("CMAKE_ARGS", "")) + shlex.split(_setting(config_settings, "cmake-args"))
    candidates = []
    for arg in extra:
        m = re.match(r"-DMMP_TDS_DIR(?::\w+)?=(.+)", arg)
        if m:
            candidates.append(Path(m.group(1)))
    if _setting(config_settings, "tds-dir"):
        candidates.append(Path(_setting(config_settings, "tds-dir")))
    if os.environ.get("TDS_ROOT"):
        candidates.append(Path(os.environ["TDS_ROOT"]))
    candidates += [
        _HERE / "third_party" / "tiny-differentiable-simulator",
        _HERE.parent / "tiny-differentiable-simulator",
        _HERE.parent / "erwin" / "tiny-differentiable-simulator",
    ]
    for c in candidates:
        resolved = c.resolve()
        if (resolved / "src" / "multi_body.hpp").is_file():
            return resolved
    return None


def build_sdist(sdist_directory, config_settings=None):
    with (_HERE / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    dist_name = re.sub(r"[-_.]+", "_", project["name"]).lower()
    version = project["version"]
    prefix = f"{dist_name}-{version}"
    sdist_name = f"{prefix}.tar.gz"
    b4_dir = _bullet4_dir(config_settings)
    tds_dir = _tds_dir(config_settings)

    entries = []
    for rel, path in _iter_tree(_HERE, _SDIST_TOP_FILES + _license_files(project), _SDIST_SUBDIRS):
        entries.append((f"{prefix}/{rel}", path.read_bytes(), 0o755 if os.access(path, os.X_OK) else 0o644))
    for rel, path in _iter_tree(b4_dir, _B4_TOP_FILES, _B4_SUBDIRS):
        entries.append(
            (f"{prefix}/third_party/bullet4/{rel}", path.read_bytes(), 0o755 if os.access(path, os.X_OK) else 0o644)
        )
    if tds_dir is not None:
        for rel, path in _iter_tree(tds_dir, _TDS_TOP_FILES, _TDS_SUBDIRS):
            entries.append((
                f"{prefix}/third_party/tiny-differentiable-simulator/{rel}",
                path.read_bytes(),
                0o755 if os.access(path, os.X_OK) else 0o644,
            ))
    entries.append((f"{prefix}/PKG-INFO", _metadata(project).encode("utf-8"), 0o644))
    entries.sort(key=lambda item: item[0])

    out_path = Path(sdist_directory) / sdist_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as raw_f, gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
        with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for arcname, data, mode in entries:
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(data)
                ti.mode = mode
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                tf.addfile(ti, io.BytesIO(data))
    return sdist_name


def _tag():
    if sys.implementation.name != "cpython":
        raise RuntimeError(f"metamorphysics builds for CPython only, not {sys.implementation.name}")
    python = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    abi = python + ("t" if sysconfig.get_config_var("Py_GIL_DISABLED") else "")
    return f"{python}-{abi}-{re.sub(r'[-.]', '_', sysconfig.get_platform())}"


def _setting(config_settings, key):
    value = (config_settings or {}).get(key, "")
    return " ".join(value) if isinstance(value, list) else value


def _run(command):
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def _version(command):
    if command is None:
        return None
    try:
        out = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(\d+)\.(\d+)", out)
    return (int(match[1]), int(match[2])) if match else None


def _build_dir(config_settings):
    return Path(_setting(config_settings, "build-dir") or _HERE / "build" / _tag()).resolve()


def _generator(build: Path):
    cache = build / "CMakeCache.txt"
    if cache.is_file():
        match = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", cache.read_text(errors="replace"), re.MULTILINE)
        if match:
            return match[1].strip()
    return os.environ.get("CMAKE_GENERATOR", "Ninja")


def _keep(copy: Path, fill):
    if not copy.is_dir():
        partial = copy.with_name(copy.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        fill(partial)
        partial.rename(copy)
    return copy


def _exe(name):
    return name + ".exe" if os.name == "nt" else name


def _cmake(build: Path):
    try:
        import cmake as package
    except ImportError:
        package = None
    if package is not None:
        bin_dir, share_dir = Path(package.CMAKE_BIN_DIR), Path(package.CMAKE_SHARE_DIR)
        modules = [d for d in share_dir.glob("cmake-*") if d.is_dir()]
        if (bin_dir / _exe("cmake")).is_file() and len(modules) == 1:
            def fill(partial):
                (partial / "bin").mkdir()
                shutil.copy2(bin_dir / _exe("cmake"), partial / "bin")
                shutil.copytree(modules[0], partial / "share" / modules[0].name)
            return str(_keep(build / f"cmake-{package.__version__}", fill) / "bin" / _exe("cmake"))
    cmake = shutil.which("cmake")
    version = _version(cmake)
    if version is None or version < MIN_CMAKE:
        raise RuntimeError(f"metamorphysics requires cmake >= {MIN_CMAKE[0]}.{MIN_CMAKE[1]}")
    return cmake


def _ninja(build: Path):
    try:
        import ninja as package
    except ImportError:
        return shutil.which("ninja")
    binary = Path(package.BIN_DIR) / _exe("ninja")
    if not binary.is_file():
        return shutil.which("ninja")
    return str(_keep(build / f"ninja-{package.__version__}", lambda p: shutil.copy2(binary, p)) / binary.name)


def _pybind11(build: Path):
    import pybind11
    copy = build / f"pybind11-{pybind11.__version__}"
    if not (copy / "share" / "cmake" / "pybind11").is_dir():
        partial = copy.with_name(copy.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(Path(pybind11.__file__).parent, partial, ignore=shutil.ignore_patterns("__pycache__"))
        partial.rename(copy)
    return copy / "share" / "cmake" / "pybind11"


def _build(config_settings):
    build = _build_dir(config_settings)
    build.mkdir(parents=True, exist_ok=True)
    cmake = _cmake(build)
    extra = shlex.split(os.environ.get("CMAKE_ARGS", "")) + shlex.split(_setting(config_settings, "cmake-args"))
    build_type = ([a.split("=", 1)[1] for a in extra if re.match(r"-DCMAKE_BUILD_TYPE(:\w+)?=", a)] or ["Release"])[-1]
    configure = [
        cmake, "-S", str(_HERE), "-B", str(build),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DPython_EXECUTABLE={os.path.realpath(sys.executable)}",
        f"-Dpybind11_DIR={_pybind11(build)}",
    ]
    if _generator(build).startswith("Ninja"):
        ninja = _ninja(build)
        if ninja is not None:
            configure.append(f"-DCMAKE_MAKE_PROGRAM={ninja}")
            if not (build / "CMakeCache.txt").exists() and "CMAKE_GENERATOR" not in os.environ:
                configure += ["-G", "Ninja"]
    _run(configure + extra)
    command = [cmake, "--build", str(build), "--config", build_type]
    if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ:
        command += ["--parallel", str(os.cpu_count() or 1)]
    _run(command)
    enabled = _cmake_options(build)
    name = "metamorphysics_cpu" if ("B4_CPU" in enabled or "MMP_CPU" in enabled) else "metamorphysics"
    name += sysconfig.get_config_var("EXT_SUFFIX")
    for module in (build / name, build / build_type / name):
        if module.is_file():
            return module
    raise RuntimeError(f"the build did not produce {name} in {build}")


def _license_files(project):
    paths = set()
    for pattern in project["license-files"]:
        files = {p.relative_to(_HERE).as_posix() for p in _HERE.glob(pattern) if p.is_file()}
        if not files:
            raise FileNotFoundError(f"No license files match {pattern}")
        paths.update(files)
    return tuple(sorted(paths))


def _metadata(project):
    fields = [("Metadata-Version", "2.4"), ("Name", project["name"]), ("Version", project["version"])]
    if "description" in project:
        fields.append(("Summary", project["description"]))
    if "requires-python" in project:
        fields.append(("Requires-Python", project["requires-python"]))
    fields.append(("License-Expression", project["license"]))
    fields += [("License-File", path) for path in _license_files(project)]
    fields += [("Classifier", c) for c in project.get("classifiers", [])]
    fields += [("Project-URL", f"{k}, {v}") for k, v in project.get("urls", {}).items()]
    fields += [("Requires-Dist", r) for r in project.get("dependencies", [])]
    for extra, requirements in project.get("optional-dependencies", {}).items():
        fields.append(("Provides-Extra", extra))
        for requirement in requirements:
            name, _, marker = requirement.partition(";")
            cond = f'extra == "{extra}"' if not marker.strip() else f'({marker.strip()}) and extra == "{extra}"'
            fields.append(("Requires-Dist", f"{name.strip()}; {cond}"))
    body = ""
    readme = project.get("readme")
    if isinstance(readme, str) and (_HERE / readme).is_file():
        fields.append(("Description-Content-Type", "text/markdown" if readme.endswith(".md") else "text/plain"))
        body = "\n" + (_HERE / readme).read_text(encoding="utf-8")
    return "".join(f"{k}: {v}\n" for k, v in fields) + body


def _digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _write_wheel(wheel_directory, files):
    with (_HERE / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    name, version, tag = re.sub(r"[-_.]+", "_", project["name"]).lower(), project["version"], _tag()
    info = f"{name}-{version}.dist-info"
    wheel_meta = f"Wheel-Version: 1.0\nGenerator: mmp_build_backend\nRoot-Is-Purelib: false\nTag: {tag}\n"
    files = {
        **files,
        f"{info}/METADATA": (_metadata(project).encode(), 0o644),
        f"{info}/WHEEL": (wheel_meta.encode(), 0o644),
    }
    for path in _license_files(project):
        files[f"{info}/licenses/{path}"] = ((_HERE / path).read_bytes(), 0o644)
    scripts = project.get("scripts")
    if scripts:
        ep_lines = ["[console_scripts]"] + [f"{k} = {v}" for k, v in scripts.items()]
        files[f"{info}/entry_points.txt"] = (("\n".join(ep_lines) + "\n").encode(), 0o644)
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for path, (data, _) in files.items():
        writer.writerow((path, "sha256=" + _digest(data), len(data)))
    writer.writerow((f"{info}/RECORD", "", ""))
    files[f"{info}/RECORD"] = (record.getvalue().encode(), 0o644)
    wheel_name = f"{name}-{version}-{tag}.whl"
    with zipfile.ZipFile(Path(wheel_directory) / wheel_name, "w") as wheel:
        for path, (data, mode) in files.items():
            entry = zipfile.ZipInfo(path)
            entry.external_attr = mode << 16
            wheel.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    return wheel_name
