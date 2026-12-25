"""Integration tests for the Metamorphysics Python module (CPU, CUDA, determinism, and PPO)."""
import numpy as np
import pytest


def _import_mmp():
    try:
        import metamorphysics as mmp
        # The CPU-only wheel also exports `metamorphysics` through a Python shim.
        return mmp, mmp.NativeWorld.__module__ != "metamorphysics_cpu" and mmp.device_count() > 0
    except ImportError:
        import metamorphysics_cpu as mmp
        return mmp, False


def _run_box_drop(mmp, device: str, steps: int = 240) -> np.ndarray:
    w = mmp.World(device=device, max_bodies=8, max_pairs_per_body=32)
    w.set_gravity([0.0, 0.0, -9.81])
    w.add_body(0.0, [0.0, 0.0, 0.0], shape=w.register_plane_shape(0, 0, 1, 0))
    box = w.register_box_shape(0.05, 0.05, 0.05)
    w.add_body(1.0, [0.0, 0.0, 0.5], shape=box)
    w.add_body(1.0, [0.01, -0.01, 0.7], shape=box)
    w.finalize()
    for _ in range(steps):
        w.step(1.0 / 240.0)
    return np.asarray(w.get_body_states()).copy()


def test_cpu_box_stack_and_determinism():
    mmp, _ = _import_mmp()
    s1 = _run_box_drop(mmp, "cpu")
    s2 = _run_box_drop(mmp, "cpu")
    assert np.all(np.isfinite(s1))
    assert abs(s1[1, 2] - 0.05) < 0.01
    assert abs(s1[2, 2] - 0.15) < 0.015
    # Bitwise identical across independent CPU runs
    assert np.array_equal(s1.view(np.uint32), s2.view(np.uint32))


def test_cross_platform_deterministic_flag_and_status_api():
    mmp, _ = _import_mmp()
    assert isinstance(mmp.is_cross_platform_deterministic(), bool)
    mmp.clear_last_error()
    assert mmp.last_error_status() == 0
    assert mmp.last_error_message() == ""


def test_struct_layout_canonical_and_compat_keys():
    mmp, _ = _import_mmp()
    layout = mmp.struct_layout
    assert "b4_RigidBodyData" in layout
    assert "MMP_RigidBodyData" in layout
    assert layout["b4_RigidBodyData"] == layout["MMP_RigidBodyData"]


def test_cuda_box_drop_and_device_transfer():
    mmp, has_cuda = _import_mmp()
    if not has_cuda:
        pytest.skip("CPU-only build")
    states = _run_box_drop(mmp, "cuda")
    assert np.all(np.isfinite(states))
    assert abs(states[1, 2] - 0.05) < 0.01

    # Transfer CPU -> CUDA -> CPU preserving warm starts
    w = mmp.World(device="cpu", max_bodies=4, max_pairs_per_body=16)
    w.set_gravity([0.0, 0.0, -9.81])
    w.add_body(0.0, [0.0, 0.0, 0.0], shape=w.register_plane_shape(0, 0, 1, 0))
    w.add_body(1.0, [0.0, 0.0, 0.3], shape=w.register_box_shape(0.05, 0.05, 0.05))
    w.finalize()
    for _ in range(30):
        w.step(1.0 / 240.0)
    w.to("cuda")
    for _ in range(120):
        w.step(1.0 / 240.0)
    z = float(np.asarray(w.get_body_states())[1, 2])
    assert np.isfinite(z) and abs(z - 0.05) < 0.01


def test_kernel_switch_strings():
    mmp, has_cuda = _import_mmp()
    if not has_cuda:
        pytest.skip("Requires CUDA and the CPU companion engine")

    # The switch changes allocation and graph capture for the process.
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-c", """
import metamorphysics as mmp
mmp.enable_kernel_switch()
mmp.set_kernel_device("integrate*", "cpu")
assert ("integrate*", "cpu") in mmp.kernel_devices()
world = mmp.World(device="cuda", max_bodies=16)
world.add_body(1, [0, 0, 1], shape=world.register_sphere_shape(0.05))
world.finalize()
world.step(1 / 60)
sites = mmp.kernel_switch_report()
assert sites
assert all(isinstance(site[key], str) for site in sites for key in ("name", "file", "status"))
"""],
        check=True,
    )


def test_metamorphysics_ppo_bundled():
    mmp, has_cuda = _import_mmp()
    if not has_cuda:
        pytest.skip("CPU-only build")
    import metamorphysics.ppo as ppo
    lib_path = ppo.build()
    assert lib_path.endswith("libmmp_ppo.so") or lib_path.endswith("mmp_ppo.dll")
    assert ppo.lib() is not None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_articulated_primal_newton_coupled_with_box(device):
    mmp, has_cuda = _import_mmp()
    if device == "cuda" and not has_cuda:
        pytest.skip("CPU-only build")
    w = mmp.World(device=device, max_bodies=16, max_pairs_per_body=32)
    w.set_solver("primal_newton")
    w.set_primal_newton(iterations=12, cg_iterations=32, tolerance=1e-6)
    w.set_gravity([0.0, 0.0, -9.81])
    w.add_body(0.0, [0.0, 0.0, 0.0], shape=w.register_plane_shape(0, 0, 1, 0))
    base_body = w.add_body(4.0, [0.0, 0.0, 0.105], shape=w.register_box_shape(0.25, 0.25, 0.10), friction=0.8)
    arm_body = w.add_body(1.0, [0.35, 0.0, 0.105], shape=w.register_box_shape(0.10, 0.03, 0.03), friction=0.8)
    block_body = w.add_body(3.0, [0.0, 0.0, 0.32], shape=w.register_box_shape(0.10, 0.10, 0.10), friction=0.8)

    model = w.add_robot_model(
        floating=True,
        parent=[-1, 0],
        joint=[0, 1],
        rotation=[[0, 0, 0, 1], [0, 0, 0, 1]],
        translation=[[0, 0, 0], [0.28, 0, 0]],
        axis=[[0, 0, 1], [0, 0, 1]],
        armature=[0.0, 0.01],
        effort_limit=[-1.0, 50.0],
        damping=[0.0, 0.2],
        mass=[4.0, 1.0],
        com=[[0, 0, 0], [0.08, 0, 0]],
        inertia=[[0.06, 0.06, 0.06, 0, 0, 0], [0.01, 0.02, 0.02, 0, 0, 0]],
        link_body=[0, 1],
        link_rotation=[[0, 0, 0, 1], [0, 0, 0, 1]],
        link_translation=[[0, 0, 0], [0.08, 0, 0]],
    )
    group = w.add_robot_group(model, [base_body, arm_body], [0], [[0.0, 0.0, 0.0]])
    w.set_robot_array(group, "q", np.array([[0.0, 0.0, 0.105, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32))
    w.set_robot_array(group, "control", np.array([[0.0, 20.0, 2.0, 0.0]], dtype=np.float32))
    w.finalize()
    for _ in range(360):
        w.step(1.0 / 240.0)
    states = np.asarray(w.get_body_states())
    base_z = float(states[base_body, 2])
    block_z = float(states[block_body, 2])
    assert np.isfinite(base_z) and abs(base_z - 0.10) < 0.015
    assert np.isfinite(block_z) and abs(block_z - 0.30) < 0.02


def test_describe_api_and_cli():
    import json
    import subprocess
    import sys

    mmp, has_cuda = _import_mmp()
    info = mmp.describe(include_layouts=False)
    assert info["package"] == "metamorphysics"
    assert info["repositories"]["tiny_differentiable_simulator"].endswith("bulletphysics/tiny-differentiable-simulator")
    assert info["solvers"]["bullet4_articulated_primal_newton"] is True
    assert "b4_RigidBodyData" in info["struct_layouts"]
    if has_cuda:
        assert info["backends"]["cuda"] is True
        assert info["solvers"]["mmp_ppo"]["available"] is True

    proc = subprocess.run(
        [sys.executable, "-m", "metamorphysics.cli", "--describe", "--json", "--no-layouts"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["package"] == "metamorphysics"
    assert parsed["version"] == info["version"] == mmp.__version__
    assert parsed["bullet4_version"] == info["bullet4_version"] == mmp.__bullet4_version__
    assert parsed["solvers"]["bullet4_pgs"] is True


def test_wheel_license_files(tmp_path):
    """Both editable and native wheels ship the license files named in their metadata."""
    import importlib.util
    import zipfile
    from email.parser import BytesParser
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("mmp_build_backend_wheel", root / "mmp_build_backend.py")
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    with zipfile.ZipFile(tmp_path / backend._write_wheel(tmp_path, {})) as wheel:
        info = next(n.removesuffix("/METADATA") for n in wheel.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(wheel.read(f"{info}/METADATA"))
        assert metadata["License-Expression"] == "Apache-2.0"
        expected = {"LICENSE"} | {p.relative_to(root).as_posix() for p in (root / "LICENSES").rglob("*") if p.is_file()}
        assert set(metadata.get_all("License-File")) == expected
        for path in expected:
            assert wheel.read(f"{info}/licenses/{path}") == (root / path).read_bytes()


def test_sdist_idempotent_round_trip(tmp_path):
    """Building an sdist, extracting it, and rebuilding an sdist produces a bit-identical tarball."""
    import hashlib
    import importlib.util
    import tarfile
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    backend_file = repo_root / "mmp_build_backend.py"
    if not backend_file.is_file():
        pytest.skip("Not running from a source checkout")

    spec = importlib.util.spec_from_file_location("mmp_build_backend_test1", backend_file)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)

    d1, d2, extract = tmp_path / "d1", tmp_path / "d2", tmp_path / "extract"
    name1 = backend.build_sdist(str(d1))
    sdist1 = d1 / name1
    assert sdist1.is_file() and sdist1.stat().st_size > 100_000

    with tarfile.open(sdist1, "r:gz") as tf:
        names = tf.getnames()
        prefix = name1.removesuffix(".tar.gz")
        for path in ("VERSION", "LICENSE", "LICENSES/README.md",
                     "docs/metamorphysics_quickstart_guide.md", "third_party/bullet4/VERSION",
                     "third_party/bullet4/extras/mmp_ppo/CMakeLists.txt",
                     "third_party/bullet4/examples/cpp_rl/wuji_eval.cu",
                     "third_party/bullet4/examples/sponge/Sponge.h"):
            assert f"{prefix}/{path}" in names
        assert any(n.endswith("/third_party/bullet4/src/bullet4/CMakeLists.txt") for n in names)
        assert any(n.endswith("/third_party/bullet4/examples/common/render_sync_cuda.cu") for n in names)
        assert any(n.endswith("/PKG-INFO") for n in names)
        # Python 3.10 added the data filter in a maintenance release.
        if hasattr(tarfile, "data_filter"):
            tf.extractall(extract, filter="data")
        else:
            tf.extractall(extract)

    extracted_root = extract / name1[:-len(".tar.gz")]
    spec2 = importlib.util.spec_from_file_location("mmp_build_backend_test2", extracted_root / "mmp_build_backend.py")
    backend2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(backend2)

    name2 = backend2.build_sdist(str(d2))
    sdist2 = d2 / name2
    assert name1 == name2
    assert hashlib.sha256(sdist1.read_bytes()).hexdigest() == hashlib.sha256(sdist2.read_bytes()).hexdigest()
